#define _GNU_SOURCE
#include "client.h"

#include <errno.h>
#include <json-c/json.h>
#include <math.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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

int receive(int channel, struct update *update, unsigned limit) {
    char bytes[PACKET_SIZE];
    bool changed = false;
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
        changed |= apply(update, packet);
        json_object_put(packet);
    }
    return changed;
}

static struct font find_font(void) {
    struct font font = {0};
    const char *override = getenv("DEPOSE_INDICATOR_FONT");
    if (override && strlen(override) < sizeof(font.path) && access(override, R_OK) == 0) {
        strcpy(font.path, override);
        return font;
    }

    FILE *match = popen("fc-match -f '%{file}\\n%{index}\\n' sans-serif 2>/dev/null", "r");
    if (match) {
        char *end = fgets(font.path, sizeof(font.path), match) ? strchr(font.path, '\n') : NULL;
        if (end) {
            *end = '\0';
            if (fscanf(match, "%ld", &font.index) != 1)
                font.index = 0;
        }
        int result = pclose(match);
        if (result == 0 && end && access(font.path, R_OK) == 0)
            return font;
    }

    const char *const paths[] = {
        "/usr/share/fonts/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
    };
    font = (struct font){0};
    for (size_t i = 0; i < sizeof(paths) / sizeof(paths[0]); i++) {
        if (access(paths[i], R_OK) == 0) {
            strcpy(font.path, paths[i]);
            break;
        }
    }
    return font;
}

static int wait_renderer(pid_t child, int parent) {
    int fd = syscall(SYS_pidfd_open, child, 0);
    struct pollfd fds[] = {{.fd = parent, .events = POLLIN}, {.fd = fd, .events = POLLIN}};
    int ready = -1;
    if (fd >= 0) {
        do {
            ready = poll(fds, 2, -1);
        } while (ready < 0 && errno == EINTR);
        close(fd);
    }
    if (ready < 0 || fds[0].revents)
        kill(child, SIGTERM);
    int status;
    pid_t waited;
    do {
        waited = waitpid(child, &status, 0);
    } while (waited < 0 && errno == EINTR);
    return waited == child && WIFEXITED(status) ? WEXITSTATUS(status) : 1;
}

static void run(int channel, int parent, const struct font *font) {
    struct pollfd fds[] = {{.fd = parent, .events = POLLIN}, {.fd = channel, .events = POLLIN}};
    pid_t supervisor = getpid();
    for (;;) {
        if (poll(fds, 2, -1) < 0) {
            if (errno == EINTR)
                continue;
            break;
        }
        if (fds[0].revents || fds[1].revents & (POLLERR | POLLHUP | POLLNVAL))
            break;
        struct update update = {0};
        int changed = receive(channel, &update, 1);
        if (changed < 0)
            break;
        if (!changed || update.status.phase == IDLE)
            continue;

        // The active renderer owns reads until it exits. Datagrams arriving during
        // teardown stay queued for the next renderer.
        pid_t child = fork();
        if (child == 0) {
            if (prctl(PR_SET_PDEATHSIG, SIGTERM) != 0 || getppid() != supervisor)
                exit(1);
            exit(render(channel, parent, update, font));
        }
        if (child < 0 || wait_renderer(child, parent) != 0)
            break;
    }
}

int main(int argc, char **argv) {
    if (argc != 3)
        return 1;
    // A datagram socket does not report peer death.
    pid_t owner = atoi(argv[2]);
    int parent = syscall(SYS_pidfd_open, owner, 0);
    if (parent < 0 || getppid() != owner)
        return 1;
    const struct font font = find_font();
    run(atoi(argv[1]), parent, &font);
    close(parent);
    return 0;
}
