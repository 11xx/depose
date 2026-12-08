#define _GNU_SOURCE
#include "client.h"

#include <errno.h>
#include <fcntl.h>
#include <json-c/json.h>
#include <limits.h>
#include <math.h>
#include <poll.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

double seconds(void) {
    struct timespec time;
    clock_gettime(CLOCK_MONOTONIC, &time);
    return time.tv_sec + time.tv_nsec / 1e9;
}

static bool valid_utf8(const unsigned char *text) {
    while (*text) {
        unsigned char lead = *text++;
        if (lead < 0x80)
            continue;
        if (lead < 0xc2 || lead > 0xf4)
            return false;
        int count = lead < 0xe0 ? 1 : lead < 0xf0 ? 2 : 3;
        unsigned min = lead == 0xe0 ? 0xa0 : lead == 0xf0 ? 0x90 : 0x80;
        unsigned max = lead == 0xed ? 0x9f : lead == 0xf4 ? 0x8f : 0xbf;
        while (count--) {
            if (*text < min || *text > max)
                return false;
            text++;
            min = 0x80;
            max = 0xbf;
        }
    }
    return true;
}

static bool apply(struct update *update, struct json_object *packet) {
    static const char *const names[] = {
        [IDLE] = "idle", [STARTING] = "starting", [RECORDING] = "recording",
        [PROCESSING] = "processing", [DELIVERED] = "delivered", [FAILED] = "failed",
    };
    struct json_object *value;
    if (!json_object_is_type(packet, json_type_object) ||
        !json_object_object_get_ex(packet, "state", &value) ||
        !json_object_is_type(value, json_type_string))
        return false;
    const char *name = json_object_get_string(value);
    enum phase phase = IDLE;
    while (phase < PHASE_COUNT && strcmp(name, names[phase]) != 0)
        phase++;
    if (phase == PHASE_COUNT)
        return false;

    struct status *status = &update->status;
    if (phase == IDLE) {
        status->phase = IDLE;
        update->hide_at = 0;
        return true;
    }
    if (phase == RECORDING) {
        if (status->phase != RECORDING)
            memset(status->levels, 0, sizeof(status->levels));
        if (json_object_object_get_ex(packet, "level", &value) && value) {
            double level = json_object_get_double(value);
            memmove(status->levels, status->levels + 1, (LEVELS - 1) * sizeof(status->levels[0]));
            status->levels[LEVELS - 1] = fmin(1, fmax(0, level));
        } else {
            memset(status->levels, 0, sizeof(status->levels));
        }
    }
    status->phase = phase;
    status->caption[0] = '\0';
    if (json_object_object_get_ex(packet, "text", &value) && json_object_is_type(value, json_type_string)) {
        const char *text = json_object_get_string(value);
        if (strlen(text) < sizeof(status->caption) && valid_utf8((const unsigned char *)text)) {
            for (size_t i = 0; ; i++) {
                status->caption[i] = text[i] == '\r' || text[i] == '\n' ? ' ' : text[i];
                if (!text[i])
                    break;
            }
        }
    }
    update->hide_at = phase == DELIVERED || phase == FAILED ? seconds() + 3.5 : 0;
    return true;
}

int receive(int channel, struct update *update, struct theme *theme, unsigned limit) {
    char bytes[PACKET_SIZE];
    int changed = 0;
    for (unsigned i = 0; i < limit; i++) {
        ssize_t size = recv(channel, bytes, sizeof(bytes), MSG_DONTWAIT | MSG_TRUNC);
        if (size < 0) {
            if (errno == EINTR)
                continue;
            if (errno != EAGAIN)
                return -1;
            break;
        }
        if (size >= (ssize_t)sizeof(bytes))
            continue;
        bytes[size] = '\0';
        struct json_object *packet = json_tokener_parse(bytes);
        struct json_object *type;
        if (json_object_object_get_ex(packet, "type", &type) &&
            json_object_is_type(type, json_type_string) &&
            strcmp(json_object_get_string(type), "theme") == 0) {
            if (theme_from_json(theme, packet))
                changed |= THEME_CHANGED;
        } else if (apply(update, packet)) {
            changed |= STATUS_CHANGED;
        }
        json_object_put(packet);
    }
    return changed;
}

static void add_face(umber_face *faces, int *count, const char *path, long index) {
    for (int i = 0; i < *count; i++) {
        if (faces[i].index == index && strcmp(faces[i].path, path) == 0)
            return;
    }
    if (access(path, R_OK) != 0)
        return;
    char *copy = strdup(path);
    if (copy) {
        // Text starts at family 0 and searches later families in the same group.
        faces[*count] = (umber_face){.path = copy, .weight = 400, .index = index, .family = *count};
        (*count)++;
    }
}

static int poll_retry(struct pollfd *fds, nfds_t count, int timeout) {
    int ready;
    do {
        ready = poll(fds, count, timeout);
    } while (ready < 0 && errno == EINTR);
    return ready;
}

static pid_t reap_child(pid_t child, int *status) {
    pid_t waited;
    do {
        waited = waitpid(child, status, 0);
    } while (waited < 0 && errno == EINTR);
    return waited;
}

static void redirect(int fd, int target) {
    if (fd == target) {
        if (fcntl(fd, F_SETFD, 0) < 0)
            _exit(127);
    } else {
        if (dup2(fd, target) < 0)
            _exit(127);
        close(fd);
    }
}

static void add_match(umber_face *faces, int *count, char *line) {
    char *tab = strrchr(line, '\t');
    if (!tab)
        return;
    char *end;
    errno = 0;
    long index = strtol(tab + 1, &end, 10);
    if (errno || index < 0 || end == tab + 1 || strcmp(end, "\n") != 0)
        return;
    *tab = '\0';
    add_face(faces, count, line, index);
}

static bool read_matches(int output, int parent, umber_face *faces, int *count) {
    struct pollfd fds[] = {{.fd = parent, .events = POLLIN}, {.fd = output, .events = POLLIN}};
    char bytes[4096], line[PATH_MAX + 32];
    size_t length = 0;
    while (*count < MAX_FACES && poll_retry(fds, 2, -1) > 0 && !fds[0].revents) {
        ssize_t size = read(output, bytes, sizeof(bytes));
        if (size < 0 && errno == EINTR)
            continue;
        if (size <= 0)
            return size == 0;
        for (ssize_t i = 0; i < size && *count < MAX_FACES; i++) {
            if (bytes[i] == '\n') {
                if (length < sizeof(line) - 1) {
                    line[length] = '\n';
                    line[length + 1] = '\0';
                    add_match(faces, count, line);
                }
                length = 0;
            } else if (length < sizeof(line) - 1) {
                line[length++] = bytes[i];
            }
        }
    }
    return false;
}

static void wait_match(pid_t child, int parent, bool eof) {
    int fd = syscall(SYS_pidfd_open, child, 0);
    struct pollfd fds[] = {{.fd = parent, .events = POLLIN}, {.fd = fd, .events = POLLIN}};
    // The child can close stdout before it exits.
    if (!eof || fd < 0 || poll_retry(fds, 2, -1) <= 0 || !fds[1].revents) {
        kill(child, SIGTERM);
        if (fd < 0 || poll_retry(&fds[1], 1, 100) <= 0)
            kill(child, SIGKILL);
    }
    if (fd >= 0)
        close(fd);
    reap_child(child, NULL);
}

static void find_matches(int parent, umber_face *faces, int *count) {
    int pipe_fds[2];
    if (pipe2(pipe_fds, O_CLOEXEC) < 0)
        return;
    pid_t supervisor = getpid();
    pid_t child = fork();
    if (child == 0) {
        if (prctl(PR_SET_PDEATHSIG, SIGTERM) != 0 || getppid() != supervisor)
            _exit(1);
        close(pipe_fds[0]);
        redirect(pipe_fds[1], STDOUT_FILENO);
        redirect(open("/dev/null", O_WRONLY | O_CLOEXEC), STDERR_FILENO);
        char *const args[] = {"fc-match", "-s", "-f", "%{file}\\t%{index}\\n", "sans-serif", NULL};
        execvp(args[0], args);
        _exit(127);
    }
    close(pipe_fds[1]);
    bool eof = child > 0 && read_matches(pipe_fds[0], parent, faces, count);
    close(pipe_fds[0]);
    if (child > 0)
        wait_match(child, parent, eof);
}

static int find_faces(int parent, umber_face *faces) {
    int count = 0;
    const char *override = getenv("DEPOSE_INDICATOR_FONT");
    if (override)
        add_face(faces, &count, override, 0);

    find_matches(parent, faces, &count);
    if (count)
        return count;

    const char *const paths[] = {
        "/usr/share/fonts/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
    };
    for (size_t i = 0; i < sizeof(paths) / sizeof(paths[0]); i++)
        add_face(faces, &count, paths[i], 0);
    return count;
}

static int wait_renderer(pid_t child, int parent) {
    int fd = syscall(SYS_pidfd_open, child, 0);
    struct pollfd fds[] = {{.fd = parent, .events = POLLIN}, {.fd = fd, .events = POLLIN}};
    int ready = -1;
    if (fd >= 0) {
        ready = poll_retry(fds, 2, -1);
        close(fd);
    }
    if (ready < 0 || fds[0].revents)
        kill(child, SIGTERM);
    int status;
    pid_t waited = reap_child(child, &status);
    return waited == child && WIFEXITED(status) ? WEXITSTATUS(status) : 1;
}

static bool release_on_hide_enabled(void) {
    const char *value = getenv("DEPOSE_INDICATOR_RELEASE_ON_HIDE");
    return value && strcmp(value, "1") == 0;
}

static void run(int channel, int parent, const umber_face *faces, int face_count) {
    // The supervisor and renderer take turns owning the socket and its theme.
    struct theme *current_theme = mmap(NULL, sizeof(*current_theme), PROT_READ | PROT_WRITE,
                                       MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (current_theme == MAP_FAILED)
        return;
    *current_theme = theme_default_dark();
    bool release_on_hide = release_on_hide_enabled();
    struct pollfd fds[] = {{.fd = parent, .events = POLLIN}, {.fd = channel, .events = POLLIN}};
    pid_t supervisor = getpid();
    if (!release_on_hide) {
        pid_t child = fork();
        if (child == 0) {
            if (prctl(PR_SET_PDEATHSIG, SIGTERM) != 0 || getppid() != supervisor)
                exit(RENDER_FAILED);
            exit(render_resident(channel, parent, NULL, current_theme, faces, face_count));
        }
        if (child < 0 || wait_renderer(child, parent) != RENDER_WAIT_SHOW) {
            munmap(current_theme, sizeof(*current_theme));
            return;
        }
    }
    for (;;) {
        if (poll(fds, 2, -1) < 0) {
            if (errno == EINTR)
                continue;
            break;
        }
        if (fds[0].revents || fds[1].revents & (POLLERR | POLLHUP | POLLNVAL))
            break;
        struct update update = {0};
        int changed = receive(channel, &update, current_theme, 1);
        if (changed < 0)
            break;
        if (!(changed & STATUS_CHANGED) || update.status.phase == IDLE)
            continue;

        // The active renderer owns reads until it exits. Datagrams arriving during
        // teardown stay queued for the next renderer.
        pid_t child = fork();
        if (child == 0) {
            if (prctl(PR_SET_PDEATHSIG, SIGTERM) != 0 || getppid() != supervisor)
                exit(RENDER_FAILED);
            if (release_on_hide)
                exit(render(channel, parent, update, current_theme, faces, face_count));
            exit(render_resident(channel, parent, &update, current_theme, faces, face_count));
        }
        if (child < 0)
            break;
        int status = wait_renderer(child, parent);
        if (release_on_hide ? status != RENDER_OK : status != RENDER_WAIT_SHOW)
            break;
    }
    munmap(current_theme, sizeof(*current_theme));
}

int main(int argc, char **argv) {
    if (argc != 3)
        return 1;
    int channel = atoi(argv[1]);
    if (fcntl(channel, F_SETFD, FD_CLOEXEC) < 0)
        return 1;
    // A datagram socket does not report peer death.
    pid_t owner = atoi(argv[2]);
    int parent = syscall(SYS_pidfd_open, owner, 0);
    if (parent < 0 || getppid() != owner)
        return 1;
    umber_face faces[MAX_FACES];
    int face_count = find_faces(parent, faces);
    run(channel, parent, faces, face_count);
    for (int i = 0; i < face_count; i++)
        free((void *)faces[i].path);
    close(parent);
    return 0;
}
