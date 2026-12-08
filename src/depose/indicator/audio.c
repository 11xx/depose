#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <pulse/pulseaudio.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <unistd.h>

enum {
    PCM_RATE = 48000,
    PCM_FRAG_BYTES = 960,       // 480 mono s16le samples = 10 ms
    RING_CAPACITY = 262144,     // ~2.7 s of 48 kHz mono s16le PCM
    MAX_DEVICE_LEN = 256,
    CONNECT_TIMEOUT_US = 2000000,
    STOP_FLUSH_TIMEOUT_US = 250000,
};

struct audio {
    pa_mainloop *ml;
    pa_mainloop_api *api;
    pa_context *ctx;
    pa_stream *stream;
    pa_io_event *channel_io;
    pa_io_event *parent_io;
    pa_io_event *out_io;
    pa_time_event *connect_timer;
    pa_time_event *flush_timer;

    int channel;
    int parent;
    int out_fd;
    bool stopping;
    bool stream_clean;
    bool quit_requested;

    bool waiting_check;
    char pending_check[MAX_DEVICE_LEN + 1];

    bool waiting_start;
    char pending_start[MAX_DEVICE_LEN + 1];
    int pending_out_fd;

    bool check_found;
    uint8_t ring[RING_CAPACITY];
    size_t ring_head;
    size_t ring_len;
};

static void send_reply(struct audio *a, const char *msg) {
    size_t len = strlen(msg);
    ssize_t n;
    do {
        n = send(a->channel, msg, len, MSG_NOSIGNAL);
    } while (n < 0 && errno == EINTR);
}

static void cancel_timer(struct audio *a, pa_time_event **timer) {
    if (*timer) {
        a->api->time_free(*timer);
        *timer = NULL;
    }
}

static void disarm_out_io(struct audio *a) {
    if (a->out_io) {
        a->api->io_free(a->out_io);
        a->out_io = NULL;
    }
}

static void close_out_fd(struct audio *a) {
    disarm_out_io(a);
    cancel_timer(a, &a->flush_timer);
    if (a->out_fd >= 0) {
        close(a->out_fd);
        a->out_fd = -1;
    }
    a->ring_head = 0;
    a->ring_len = 0;
}

static void disconnect_stream_only(struct audio *a) {
    if (a->stream) {
        pa_stream_set_state_callback(a->stream, NULL, NULL);
        pa_stream_set_read_callback(a->stream, NULL, NULL);
        (void)pa_stream_disconnect(a->stream);
        pa_stream_unref(a->stream);
        a->stream = NULL;
    }
}

static void finish_stop_if_waiting(struct audio *a, bool ok) {
    if (!a->stopping)
        return;
    a->stopping = false;
    close_out_fd(a);
    send_reply(a, ok ? "0" : "1");
}

static void teardown_stream(struct audio *a, bool clean) {
    disconnect_stream_only(a);
    close_out_fd(a);
    a->stream_clean = clean;
    if (a->stopping) {
        a->stopping = false;
        send_reply(a, clean ? "0" : "1");
    }
}

static bool ring_push(struct audio *a, const uint8_t *data, size_t len) {
    if (len > RING_CAPACITY - a->ring_len)
        return false;
    size_t tail = (a->ring_head + a->ring_len) % RING_CAPACITY;
    size_t first = RING_CAPACITY - tail;
    if (first > len)
        first = len;
    memcpy(a->ring + tail, data, first);
    if (len > first)
        memcpy(a->ring, data + first, len - first);
    a->ring_len += len;
    return true;
}

static bool ring_push_zeros(struct audio *a, size_t len) {
    if (len > RING_CAPACITY - a->ring_len)
        return false;
    size_t tail = (a->ring_head + a->ring_len) % RING_CAPACITY;
    size_t first = RING_CAPACITY - tail;
    if (first > len)
        first = len;
    memset(a->ring + tail, 0, first);
    if (len > first)
        memset(a->ring, 0, len - first);
    a->ring_len += len;
    return true;
}

static bool flush_ring(struct audio *a) {
    while (a->ring_len > 0 && a->out_fd >= 0) {
        size_t chunk = RING_CAPACITY - a->ring_head;
        if (chunk > a->ring_len)
            chunk = a->ring_len;
        ssize_t n = write(a->out_fd, a->ring + a->ring_head, chunk);
        if (n < 0) {
            if (errno == EINTR)
                continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK)
                return true;
            return false;
        }
        if (n == 0)
            return false;
        a->ring_head = (a->ring_head + (size_t)n) % RING_CAPACITY;
        a->ring_len -= (size_t)n;
    }
    return true;
}

static void on_out_writable(pa_mainloop_api *api, pa_io_event *ev, int fd, pa_io_event_flags_t flags, void *userdata);

static void arm_out_io(struct audio *a) {
    if (!a->out_io && a->out_fd >= 0) {
        a->out_io = a->api->io_new(
            a->api, a->out_fd,
            PA_IO_EVENT_OUTPUT | PA_IO_EVENT_HANGUP | PA_IO_EVENT_ERROR,
            on_out_writable, a);
    }
}

static void on_out_writable(pa_mainloop_api *api, pa_io_event *ev, int fd, pa_io_event_flags_t flags, void *userdata) {
    (void)api;
    (void)ev;
    (void)fd;
    struct audio *a = userdata;
    if (flags & (PA_IO_EVENT_HANGUP | PA_IO_EVENT_ERROR)) {
        teardown_stream(a, false);
        return;
    }
    if (!flush_ring(a)) {
        teardown_stream(a, false);
        return;
    }
    if (a->ring_len == 0) {
        disarm_out_io(a);
        if (a->stopping && !a->stream)
            finish_stop_if_waiting(a, true);
    }
}

static bool write_pcm(struct audio *a, const uint8_t *data, size_t len) {
    if (a->out_fd < 0)
        return false;
    if (a->ring_len == 0) {
        while (len > 0) {
            ssize_t n = write(a->out_fd, data, len);
            if (n < 0) {
                if (errno == EINTR)
                    continue;
                if (errno == EAGAIN || errno == EWOULDBLOCK)
                    break;
                return false;
            }
            if (n == 0)
                return false;
            data += n;
            len -= (size_t)n;
        }
    }
    if (len > 0) {
        if (!ring_push(a, data, len))
            return false;
        arm_out_io(a);
    }
    return true;
}

static bool write_zeros(struct audio *a, size_t len) {
    len &= ~(size_t)1;
    if (len == 0)
        return true;
    if (a->out_fd < 0)
        return false;
    static const uint8_t zeros[4096] = {0};
    if (a->ring_len == 0) {
        while (len > 0) {
            size_t chunk = len > sizeof(zeros) ? sizeof(zeros) : len;
            ssize_t n = write(a->out_fd, zeros, chunk);
            if (n < 0) {
                if (errno == EINTR)
                    continue;
                if (errno == EAGAIN || errno == EWOULDBLOCK)
                    break;
                return false;
            }
            if (n == 0)
                return false;
            len -= (size_t)n;
        }
    }
    if (len > 0) {
        if (!ring_push_zeros(a, len))
            return false;
        arm_out_io(a);
    }
    return true;
}

static void drain_stream_peek(struct audio *a, pa_stream *s) {
    while (a->stream == s && pa_stream_readable_size(s) > 0) {
        const void *data = NULL;
        size_t len = 0;
        if (pa_stream_peek(s, &data, &len) < 0) {
            teardown_stream(a, false);
            return;
        }
        if (len == 0)
            break;
        bool ok = data ? write_pcm(a, (const uint8_t *)data, len) : write_zeros(a, len);
        pa_stream_drop(s);
        if (!ok) {
            teardown_stream(a, false);
            return;
        }
    }
}

static void on_stream_read(pa_stream *s, size_t nbytes, void *userdata) {
    (void)nbytes;
    struct audio *a = userdata;
    drain_stream_peek(a, s);
}

static void on_stream_state(pa_stream *s, void *userdata) {
    struct audio *a = userdata;
    if (a->stream != s)
        return;
    pa_stream_state_t st = pa_stream_get_state(s);
    if (st == PA_STREAM_FAILED || st == PA_STREAM_TERMINATED)
        teardown_stream(a, false);
}

static void on_source_info(pa_context *c, const pa_source_info *info, int eol, void *userdata) {
    (void)c;
    struct audio *a = userdata;
    if (eol == 0 && info != NULL) {
        a->check_found = true;
        return;
    }
    if (eol != 0)
        send_reply(a, a->check_found ? "1" : "0");
}

static void dispatch_check(struct audio *a, const char *device) {
    a->check_found = false;
    pa_operation *op = pa_context_get_source_info_by_name(a->ctx, device, on_source_info, a);
    if (!op) {
        send_reply(a, "E");
        return;
    }
    pa_operation_unref(op);
}

static void dispatch_start(struct audio *a, const char *device, int out_fd) {
    if (a->stream || a->out_fd >= 0)
        teardown_stream(a, false);
    int flags = fcntl(out_fd, F_GETFL, 0);
    if (flags < 0 || fcntl(out_fd, F_SETFL, flags | O_NONBLOCK) < 0) {
        close(out_fd);
        send_reply(a, "E");
        return;
    }
    pa_sample_spec ss = {.format = PA_SAMPLE_S16LE, .rate = PCM_RATE, .channels = 1};
    pa_stream *stream = pa_stream_new(a->ctx, "dictation", &ss, NULL);
    if (!stream) {
        close(out_fd);
        send_reply(a, "E");
        return;
    }
    a->stream = stream;
    a->out_fd = out_fd;
    a->stopping = false;
    a->stream_clean = true;
    a->ring_head = 0;
    a->ring_len = 0;

    pa_stream_set_state_callback(stream, on_stream_state, a);
    pa_stream_set_read_callback(stream, on_stream_read, a);

    pa_buffer_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.maxlength = (uint32_t)-1;
    attr.tlength = (uint32_t)-1;
    attr.prebuf = (uint32_t)-1;
    attr.minreq = (uint32_t)-1;
    attr.fragsize = PCM_FRAG_BYTES;

    const char *target = device[0] ? device : NULL;
    if (pa_stream_connect_record(stream, target, &attr, PA_STREAM_ADJUST_LATENCY) < 0) {
        teardown_stream(a, false);
        send_reply(a, "E");
        return;
    }
    send_reply(a, "OK");
}

static void fail_pending_ops(struct audio *a) {
    if (a->waiting_check) {
        a->waiting_check = false;
        send_reply(a, "E");
    }
    if (a->waiting_start) {
        a->waiting_start = false;
        if (a->pending_out_fd >= 0) {
            close(a->pending_out_fd);
            a->pending_out_fd = -1;
        }
        send_reply(a, "E");
    }
}

static void drop_context(struct audio *a) {
    cancel_timer(a, &a->connect_timer);
    if (a->stream || a->out_fd >= 0)
        teardown_stream(a, false);
    if (a->ctx) {
        pa_context_set_state_callback(a->ctx, NULL, NULL);
        pa_context_disconnect(a->ctx);
        pa_context_unref(a->ctx);
        a->ctx = NULL;
    }
    fail_pending_ops(a);
}

static void on_connect_timeout(pa_mainloop_api *api, pa_time_event *ev, const struct timeval *tv, void *userdata) {
    (void)api;
    (void)ev;
    (void)tv;
    struct audio *a = userdata;
    a->connect_timer = NULL;
    drop_context(a);
}

static void on_context_state(pa_context *c, void *userdata) {
    struct audio *a = userdata;
    if (a->ctx != c)
        return;
    pa_context_state_t st = pa_context_get_state(c);
    if (st == PA_CONTEXT_READY) {
        cancel_timer(a, &a->connect_timer);
        if (a->waiting_check) {
            a->waiting_check = false;
            dispatch_check(a, a->pending_check);
        }
        if (a->waiting_start) {
            a->waiting_start = false;
            int fd = a->pending_out_fd;
            a->pending_out_fd = -1;
            dispatch_start(a, a->pending_start, fd);
        }
    } else if (st == PA_CONTEXT_FAILED || st == PA_CONTEXT_TERMINATED) {
        drop_context(a);
    }
}

static bool ensure_context(struct audio *a) {
    if (a->ctx) {
        pa_context_state_t st = pa_context_get_state(a->ctx);
        if (st == PA_CONTEXT_READY || st == PA_CONTEXT_CONNECTING ||
            st == PA_CONTEXT_AUTHORIZING || st == PA_CONTEXT_SETTING_NAME)
            return true;
        drop_context(a);
    }
    a->ctx = pa_context_new(a->api, "depose-dictation");
    if (!a->ctx)
        return false;
    pa_context_set_state_callback(a->ctx, on_context_state, a);
    if (pa_context_connect(a->ctx, NULL, PA_CONTEXT_NOFLAGS, NULL) < 0) {
        pa_context_set_state_callback(a->ctx, NULL, NULL);
        pa_context_unref(a->ctx);
        a->ctx = NULL;
        return false;
    }
    struct timeval tv;
    pa_gettimeofday(&tv);
    pa_timeval_add(&tv, CONNECT_TIMEOUT_US);
    a->connect_timer = a->api->time_new(a->api, &tv, on_connect_timeout, a);
    return true;
}

static void on_flush_timeout(pa_mainloop_api *api, pa_time_event *ev, const struct timeval *tv, void *userdata) {
    (void)api;
    (void)ev;
    (void)tv;
    struct audio *a = userdata;
    a->flush_timer = NULL;
    finish_stop_if_waiting(a, false);
}

static void handle_stop(struct audio *a) {
    if (a->waiting_start) {
        a->waiting_start = false;
        if (a->pending_out_fd >= 0) {
            close(a->pending_out_fd);
            a->pending_out_fd = -1;
        }
        send_reply(a, "0");
        return;
    }
    if (!a->stream && a->out_fd < 0) {
        send_reply(a, a->stream_clean ? "0" : "1");
        return;
    }
    a->stopping = true;
    if (a->stream) {
        drain_stream_peek(a, a->stream);
        disconnect_stream_only(a);
    }
    if (!a->stopping)
        return;
    if (!flush_ring(a)) {
        finish_stop_if_waiting(a, false);
        return;
    }
    if (a->ring_len == 0) {
        finish_stop_if_waiting(a, true);
        return;
    }
    arm_out_io(a);
    struct timeval tv;
    pa_gettimeofday(&tv);
    pa_timeval_add(&tv, STOP_FLUSH_TIMEOUT_US);
    a->flush_timer = a->api->time_new(a->api, &tv, on_flush_timeout, a);
}

static void request_quit(struct audio *a) {
    if (a->quit_requested)
        return;
    a->quit_requested = true;
    a->api->quit(a->api, 0);
}

static void on_parent_exit(pa_mainloop_api *api, pa_io_event *ev, int fd, pa_io_event_flags_t flags, void *userdata) {
    (void)api;
    (void)ev;
    (void)fd;
    (void)flags;
    request_quit((struct audio *)userdata);
}

static void on_channel_event(pa_mainloop_api *api, pa_io_event *ev, int fd, pa_io_event_flags_t flags, void *userdata) {
    (void)api;
    (void)ev;
    (void)fd;
    struct audio *a = userdata;
    if (flags & (PA_IO_EVENT_HANGUP | PA_IO_EVENT_ERROR)) {
        request_quit(a);
        return;
    }
    char buf[512];
    union {
        char buf[CMSG_SPACE(sizeof(int))];
        struct cmsghdr align;
    } control;
    struct iovec iov = {.iov_base = buf, .iov_len = sizeof(buf) - 1};
    struct msghdr msg;
    memset(&msg, 0, sizeof(msg));
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = control.buf;
    msg.msg_controllen = sizeof(control.buf);

    ssize_t n = recvmsg(a->channel, &msg, MSG_CMSG_CLOEXEC | MSG_DONTWAIT);
    if (n <= 0) {
        if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK))
            return;
        request_quit(a);
        return;
    }
    buf[n] = '\0';

    int passed_fd = -1;
    for (struct cmsghdr *cm = CMSG_FIRSTHDR(&msg); cm != NULL; cm = CMSG_NXTHDR(&msg, cm)) {
        if (cm->cmsg_level == SOL_SOCKET && cm->cmsg_type == SCM_RIGHTS &&
            cm->cmsg_len >= CMSG_LEN(sizeof(int))) {
            int received_fd = -1;
            memcpy(&received_fd, CMSG_DATA(cm), sizeof(received_fd));
            if (passed_fd < 0)
                passed_fd = received_fd;
            else if (received_fd >= 0)
                close(received_fd);
        }
    }

    if (strcmp(buf, "ping") == 0) {
        if (passed_fd >= 0)
            close(passed_fd);
        send_reply(a, "pong");
        return;
    }
    if (strcmp(buf, "stop") == 0) {
        if (passed_fd >= 0)
            close(passed_fd);
        handle_stop(a);
        return;
    }
    if (strcmp(buf, "abort") == 0) {
        if (passed_fd >= 0)
            close(passed_fd);
        if (a->waiting_start) {
            a->waiting_start = false;
            if (a->pending_out_fd >= 0) {
                close(a->pending_out_fd);
                a->pending_out_fd = -1;
            }
        }
        teardown_stream(a, false);
        send_reply(a, "0");
        return;
    }
    if (strncmp(buf, "check\n", 6) == 0) {
        if (passed_fd >= 0)
            close(passed_fd);
        const char *device = buf + 6;
        if (device[0] == '\0' || strlen(device) > MAX_DEVICE_LEN) {
            send_reply(a, "0");
            return;
        }
        if (!ensure_context(a)) {
            send_reply(a, "E");
            return;
        }
        if (pa_context_get_state(a->ctx) == PA_CONTEXT_READY) {
            dispatch_check(a, device);
        } else {
            a->waiting_check = true;
            snprintf(a->pending_check, sizeof(a->pending_check), "%s", device);
        }
        return;
    }
    if (strncmp(buf, "start\n", 6) == 0) {
        const char *device = buf + 6;
        if (passed_fd < 0 || strlen(device) > MAX_DEVICE_LEN) {
            if (passed_fd >= 0)
                close(passed_fd);
            send_reply(a, "E");
            return;
        }
        if (!ensure_context(a)) {
            close(passed_fd);
            send_reply(a, "E");
            return;
        }
        if (pa_context_get_state(a->ctx) == PA_CONTEXT_READY) {
            dispatch_start(a, device, passed_fd);
        } else {
            if (a->waiting_start && a->pending_out_fd >= 0)
                close(a->pending_out_fd);
            a->waiting_start = true;
            a->pending_out_fd = passed_fd;
            snprintf(a->pending_start, sizeof(a->pending_start), "%s", device);
        }
        return;
    }

    if (passed_fd >= 0)
        close(passed_fd);
    send_reply(a, "E");
}

int main(int argc, char **argv) {
    if (argc != 3)
        return 1;
    int channel = atoi(argv[1]);
    if (fcntl(channel, F_SETFD, FD_CLOEXEC) < 0)
        return 1;
    pid_t owner = atoi(argv[2]);
    int parent = (int)syscall(SYS_pidfd_open, owner, 0);
    if (parent < 0 || getppid() != owner)
        return 1;
    (void)fcntl(parent, F_SETFD, FD_CLOEXEC);
    signal(SIGPIPE, SIG_IGN);

    struct audio state;
    memset(&state, 0, sizeof(state));
    state.channel = channel;
    state.parent = parent;
    state.out_fd = -1;
    state.pending_out_fd = -1;
    state.stream_clean = true;

    state.ml = pa_mainloop_new();
    if (!state.ml) {
        close(parent);
        return 1;
    }
    state.api = pa_mainloop_get_api(state.ml);
    state.channel_io = state.api->io_new(
        state.api, channel, PA_IO_EVENT_INPUT | PA_IO_EVENT_HANGUP | PA_IO_EVENT_ERROR,
        on_channel_event, &state);
    state.parent_io = state.api->io_new(
        state.api, parent, PA_IO_EVENT_INPUT | PA_IO_EVENT_HANGUP | PA_IO_EVENT_ERROR,
        on_parent_exit, &state);

    // Pre-connect an idle pa_context (zero open streams) so first check/start is instant.
    (void)ensure_context(&state);

    int retval = 0;
    pa_mainloop_run(state.ml, &retval);

    drop_context(&state);
    if (state.channel_io)
        state.api->io_free(state.channel_io);
    if (state.parent_io)
        state.api->io_free(state.parent_io);
    pa_mainloop_free(state.ml);
    close(parent);
    return 0;
}
