#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>

enum { REPLY_LIMIT = 16384 };

static bool read_edge_tick(unsigned long long *out) {
    int fd = open("/proc/self/stat", O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        return false;
    char buf[4096];
    size_t total = 0;
    while (total + 1 < sizeof(buf)) {
        ssize_t n = read(fd, buf + total, sizeof(buf) - 1 - total);
        if (n < 0) {
            if (errno == EINTR)
                continue;
            close(fd);
            return false;
        }
        if (n == 0)
            break;
        total += (size_t)n;
    }
    close(fd);
    buf[total] = '\0';

    const char *after = strrchr(buf, ')');
    if (!after)
        return false;
    const char *p = after + 1;
    // Match intake_client.edge: token index 19 (0-based) after the last ')'.
    for (int field = 0; field < 20; field++) {
        while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')
            p++;
        if (*p == '\0')
            return false;
        if (field == 19)
            break;
        while (*p != '\0' && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r')
            p++;
    }
    char *end = NULL;
    errno = 0;
    unsigned long long tick = strtoull(p, &end, 10);
    if (errno != 0 || end == p || (*end != '\0' && *end != ' ' && *end != '\t' && *end != '\n' && *end != '\r'))
        return false;
    *out = tick;
    return true;
}

static const char *skip_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r'))
        p++;
    return p;
}

static const char *skip_json_string(const char *p, const char *end) {
    if (p >= end || *p != '"')
        return NULL;
    p++;
    while (p < end) {
        if (*p == '\\') {
            p += 2;
            if (p > end)
                return NULL;
            continue;
        }
        if (*p == '"')
            return p + 1;
        p++;
    }
    return NULL;
}

static const char *skip_json_value(const char *p, const char *end, int depth) {
    if (depth > 32)
        return NULL;
    p = skip_ws(p, end);
    if (p >= end)
        return NULL;
    if (*p == '"')
        return skip_json_string(p, end);
    if (*p == '{' || *p == '[') {
        char close_ch = *p == '{' ? '}' : ']';
        p = skip_ws(p + 1, end);
        if (p < end && *p == close_ch)
            return p + 1;
        while (p < end) {
            if (close_ch == '}') {
                p = skip_json_string(p, end);
                if (!p)
                    return NULL;
                p = skip_ws(p, end);
                if (p >= end || *p != ':')
                    return NULL;
                p++;
            }
            p = skip_json_value(p, end, depth + 1);
            if (!p)
                return NULL;
            p = skip_ws(p, end);
            if (p >= end)
                return NULL;
            if (*p == close_ch)
                return p + 1;
            if (*p != ',')
                return NULL;
            p = skip_ws(p + 1, end);
        }
        return NULL;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' &&
           *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r')
        p++;
    return p;
}

static bool extract_top_level_error(const char *json, size_t len, char *out, size_t capacity) {
    const char *end = json + len;
    const char *p = skip_ws(json, end);
    if (p >= end || *p != '{')
        return false;
    p = skip_ws(p + 1, end);
    while (p < end && *p != '}') {
        const char *key_start = p;
        const char *key_end = skip_json_string(p, end);
        if (!key_end)
            return false;
        p = skip_ws(key_end, end);
        if (p >= end || *p != ':')
            return false;
        p = skip_ws(p + 1, end);
        bool is_error = (size_t)(key_end - key_start) == 7 && memcmp(key_start, "\"error\"", 7) == 0;
        if (is_error) {
            if (p < end && *p == '"') {
                p++;
                size_t pos = 0;
                while (p < end && *p != '"') {
                    char ch = *p++;
                    if (ch == '\\' && p < end) {
                        char esc = *p++;
                        switch (esc) {
                        case '"': ch = '"'; break;
                        case '\\': ch = '\\'; break;
                        case '/': ch = '/'; break;
                        case 'b': ch = '\b'; break;
                        case 'f': ch = '\f'; break;
                        case 'n': ch = '\n'; break;
                        case 'r': ch = '\r'; break;
                        case 't': ch = '\t'; break;
                        default: ch = esc; break;
                        }
                    }
                    if (pos + 1 < capacity)
                        out[pos++] = ch;
                }
                out[pos] = '\0';
                return true;
            }
            snprintf(out, capacity, "request failed");
            return true;
        }
        p = skip_json_value(p, end, 1);
        if (!p)
            return false;
        p = skip_ws(p, end);
        if (p < end && *p == ',')
            p = skip_ws(p + 1, end);
    }
    return false;
}

static bool write_all(int fd, const char *buf, size_t len) {
    while (len > 0) {
        ssize_t n = write(fd, buf, len);
        if (n < 0) {
            if (errno == EINTR)
                continue;
            return false;
        }
        buf += n;
        len -= (size_t)n;
    }
    return true;
}

int main(int argc, char **argv) {
    static const char usage[] =
        "usage: depose-dictation-edge start|start-fast|start-audio|audio|flip|stop|cancel|status|paste|paste-audio|recover|dictionary|collect";
    if (argc != 2) {
        fprintf(stderr, "%s\n", usage);
        return 2;
    }
    const char *action = argv[1];
    bool needs_tick = strcmp(action, "start") == 0 || strcmp(action, "start-fast") == 0 || strcmp(action, "stop") == 0 ||
                      strcmp(action, "cancel") == 0 || strcmp(action, "start-audio") == 0 || strcmp(action, "audio") == 0 ||
                      strcmp(action, "flip") == 0;
    if (!needs_tick && strcmp(action, "status") != 0 && strcmp(action, "paste") != 0 && strcmp(action, "paste-audio") != 0 &&
        strcmp(action, "dictionary") != 0 && strcmp(action, "collect") != 0 && strcmp(action, "recover") != 0) {
        fprintf(stderr, "%s\n", usage);
        return 2;
    }

    char request[128];
    int req_len;
    if (needs_tick) {
        unsigned long long tick = 0;
        if (!read_edge_tick(&tick)) {
            fprintf(stderr, "depose dictation: could not read process start tick\n");
            return 1;
        }
        req_len = snprintf(request, sizeof(request), "{\"action\":\"%s\",\"edge_tick\":%llu}", action, tick);
    } else {
        req_len = snprintf(request, sizeof(request), "{\"action\":\"%s\"}", action);
    }
    if (req_len < 0 || (size_t)req_len >= sizeof(request)) {
        fprintf(stderr, "depose dictation: request too large\n");
        return 1;
    }

    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    const char *runtime = getenv("XDG_RUNTIME_DIR");
    int path_len;
    if (runtime && runtime[0] != '\0')
        path_len = snprintf(addr.sun_path, sizeof(addr.sun_path), "%s/depose-intake.sock", runtime);
    else
        path_len = snprintf(addr.sun_path, sizeof(addr.sun_path), "/run/user/%u/depose-intake.sock",
                            (unsigned)getuid());
    if (path_len < 0 || (size_t)path_len >= sizeof(addr.sun_path)) {
        fprintf(stderr, "depose dictation: socket path too long\n");
        return 1;
    }

    int fd = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
    if (fd < 0) {
        fprintf(stderr, "depose dictation: %s\n", strerror(errno));
        return 1;
    }
    struct timeval timeout = {.tv_sec = 15, .tv_usec = 0};
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
    (void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));

    if (connect(fd, (const struct sockaddr *)&addr, sizeof(addr)) < 0) {
        fprintf(stderr, "depose dictation: %s\n", strerror(errno));
        close(fd);
        return 1;
    }

    ssize_t sent;
    do {
        sent = send(fd, request, (size_t)req_len, MSG_NOSIGNAL);
    } while (sent < 0 && errno == EINTR);
    if (sent != req_len) {
        fprintf(stderr, "depose dictation: %s\n", strerror(sent < 0 ? errno : EIO));
        close(fd);
        return 1;
    }

    char reply[REPLY_LIMIT + 1];
    ssize_t got;
    do {
        got = recv(fd, reply, REPLY_LIMIT, MSG_TRUNC);
    } while (got < 0 && errno == EINTR);
    int recv_err = errno;
    close(fd);
    if (got <= 0 || got > REPLY_LIMIT) {
        fprintf(stderr, "depose dictation: %s\n", got < 0 ? strerror(recv_err) : "invalid daemon reply");
        return 1;
    }
    reply[got] = '\0';

    char error_msg[512];
    if (extract_top_level_error(reply, (size_t)got, error_msg, sizeof(error_msg))) {
        fprintf(stderr, "depose dictation: %s\n", error_msg);
        return 1;
    }

    if (!write_all(STDOUT_FILENO, reply, (size_t)got) || !write_all(STDOUT_FILENO, "\n", 1))
        return 1;
    return 0;
}
