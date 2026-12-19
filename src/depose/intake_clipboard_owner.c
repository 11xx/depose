/*
 * Windowless owner for the Wayland clipboard only. The parent passes a control
 * socket and streams the transcript on stdin. An optional fourth argument,
 * `file:URI_BYTES:GNOME_BYTES`, offers one file instead: stdin then holds the
 * `text/uri-list` body, the `x-special/gnome-copied-files` body and the plain
 * path, in that order, and the first two lengths split them.
 * '+' means the temporary selection was observed. A release byte or EOF
 * retires it. 'R' confirms release processing; the restored source then lives
 * until the compositor cancels it.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>
#include <wayland-client.h>

enum { MAX_FORMATS = 128, MAX_SENDS = MAX_FORMATS, TIMEOUT_MS = 3000, BLOCK = 16384 };

struct data_control {
    struct wl_interface manager, device, source, offer;
};

/* The ext and wlr interfaces share opcodes, with primary selection added at
 * version 2 of wlr. These are the client-side message tables for both. */
#define DATA_CONTROL(id, prefix, suffix, version, primary)                            \
    static const struct data_control id;                                             \
    static const struct wl_interface *id##_source[] = {&id.source};                  \
    static const struct wl_interface *id##_device[] = {&id.device, &wl_seat_interface};\
    static const struct wl_interface *id##_offer[] = {&id.offer};                    \
    static const struct data_control id = {                                           \
        .manager = {prefix "_manager" suffix, version, 3, (struct wl_message[]){     \
            {"create_data_source", "n", id##_source},                                \
            {"get_data_device", "no", id##_device}, {"destroy", "", NULL}}, 0, NULL},  \
        .device = {prefix "_device" suffix, version, 3, (struct wl_message[]){       \
            {"set_selection", "?o", id##_source}, {"destroy", "", NULL},              \
            {"set_primary_selection", primary "?o", id##_source}},                   \
            4, (struct wl_message[]){{"data_offer", "n", id##_offer},                 \
            {"selection", "?o", id##_offer}, {"finished", "", NULL},                 \
            {"primary_selection", primary "?o", id##_offer}}},                       \
        .source = {prefix "_source" suffix, 1, 2, (struct wl_message[]){              \
            {"offer", "s", NULL}, {"destroy", "", NULL}}, 2, (struct wl_message[]){    \
            {"send", "sh", NULL}, {"cancelled", "", NULL}}},                           \
        .offer = {prefix "_offer" suffix, 1, 2, (struct wl_message[]){                \
            {"receive", "sh", NULL}, {"destroy", "", NULL}}, 1, (struct wl_message[]){\
            {"offer", "s", NULL}}}                                                    \
    }

DATA_CONTROL(ext, "ext_data_control", "_v1", 1, "");
DATA_CONTROL(wlr, "zwlr_data_control", "_v1", 2, "2");

struct payload {
    char *mime;
    off_t start, size;
};

struct source {
    struct wl_proxy *proxy;
    struct payload *items;
    size_t count;
    int fd;
};

struct transfer {
    int out, input;
    off_t offset, left;
    int64_t deadline;
};

struct owner {
    struct wl_display *display;
    struct wl_proxy *device, *manager, *selection;
    const struct data_control *protocol;
    uint32_t seat, seat_version, ext_name, wlr_name, wlr_version;
    size_t seats;
    unsigned generation;
    bool finished, collecting, invalid, marker_offered, temporary_selected;
    char *names[MAX_FORMATS];
    size_t count;
    const char *marker;
    struct source temporary, original;
    struct transfer sends[MAX_SENDS];
};

static int64_t now_ms(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (int64_t)t.tv_sec * 1000 + t.tv_nsec / 1000000;
}

static void destroy(struct wl_proxy *proxy)
{
    if (proxy)
        wl_proxy_marshal_flags(proxy, 1, NULL, wl_proxy_get_version(proxy),
                               WL_MARSHAL_FLAG_DESTROY);
}

static void free_names(struct owner *owner)
{
    for (size_t i = 0; i < owner->count; i++)
        free(owner->names[i]);
    owner->count = 0;
}

static void mime_offered(void *data, struct wl_proxy *offer, const char *mime)
{
    struct owner *owner = data;
    (void)offer;
    if (!strcmp(mime, owner->marker))
        owner->marker_offered = true;
    if (!owner->collecting || owner->generation)
        return;

    /* A pending Depose paste cannot become the original for another paste. */
    static const char temporary_prefix[] = "application/x-depose-paste-";
    if (!strncmp(mime, temporary_prefix, sizeof(temporary_prefix) - 1) &&
        strlen(mime + sizeof(temporary_prefix) - 1) == 32 &&
        strspn(mime + sizeof(temporary_prefix) - 1, "0123456789abcdef") == 32) {
        owner->invalid = true;
        return;
    }

    /* ICCCM queries and side-effect targets do not carry selection data. */
    static const char *const protocol_targets[] = {
        "TARGETS", "MULTIPLE", "SAVE_TARGETS", "TIMESTAMP", "INCR",
        "DELETE", "INSERT_SELECTION", "INSERT_PROPERTY",
    };
    for (size_t i = 0; i < sizeof(protocol_targets) / sizeof(*protocol_targets); i++)
        if (!strcmp(mime, protocol_targets[i]))
            return;
    for (size_t i = 0; i < owner->count; i++)
        if (!strcmp(mime, owner->names[i]))
            return;
    if (!*mime || owner->count == MAX_FORMATS) {
        owner->invalid = true;
        return;
    }
    char *name = strdup(mime);
    if (!name) {
        owner->invalid = true;
        return;
    }
    owner->names[owner->count++] = name;
}

static void (*offer_listener[])(void) = {(void (*)(void))mime_offered};

static void offered(void *data, struct wl_proxy *device, struct wl_proxy *offer)
{
    struct owner *owner = data;
    (void)device;
    owner->marker_offered = false;
    wl_proxy_add_listener(offer, offer_listener, owner);
}

static void selected(void *data, struct wl_proxy *device, struct wl_proxy *offer)
{
    struct owner *owner = data;
    (void)device;
    destroy(owner->selection);
    owner->selection = offer;
    owner->generation++;
    owner->temporary_selected = offer && owner->marker_offered;
    if (!owner->collecting) {
        destroy(owner->selection);
        owner->selection = NULL;
    }
}

static void primary_selected(void *data, struct wl_proxy *device, struct wl_proxy *offer)
{
    struct owner *owner = data;
    (void)device;
    destroy(offer);
    if (owner->collecting && !owner->generation) {
        free_names(owner);
        owner->invalid = false;
    }
}

static void finished(void *data, struct wl_proxy *device)
{
    struct owner *owner = data;
    (void)device;
    owner->finished = true;
}

static void (*device_listener[])(void) = {
    (void (*)(void))offered, (void (*)(void))selected,
    (void (*)(void))finished, (void (*)(void))primary_selected,
};

static void global(void *data, struct wl_registry *registry, uint32_t name,
                   const char *interface, uint32_t version)
{
    struct owner *owner = data;
    (void)registry;
    if (!strcmp(interface, wl_seat_interface.name)) {
        owner->seat = name;
        owner->seat_version = version < 5 ? version : 5;
        owner->seats++;
    } else if (!strcmp(interface, ext.manager.name)) {
        owner->ext_name = name;
    } else if (!strcmp(interface, wlr.manager.name)) {
        owner->wlr_name = name;
        owner->wlr_version = version < 2 ? version : 2;
    }
}

static void global_removed(void *data, struct wl_registry *registry, uint32_t name)
{
    struct owner *owner = data;
    (void)registry;
    if (name == owner->seat)
        owner->finished = true;
}

static const struct wl_registry_listener registry_listener = {global, global_removed};

static void finish_send(struct transfer *send)
{
    close(send->out);
    close(send->input);
    send->out = -1;
}

static void write_payload(struct transfer *send)
{
    char block[BLOCK];
    size_t count = send->left > BLOCK ? BLOCK : (size_t)send->left;
    ssize_t got = pread(send->input, block, count, send->offset);
    if (got <= 0) {
        finish_send(send);
        return;
    }
    ssize_t written = write(send->out, block, (size_t)got);
    int error = errno;
    explicit_bzero(block, (size_t)got);
    if (written < 0 && (error == EAGAIN || error == EINTR))
        return;
    if (written <= 0) {
        finish_send(send);
        return;
    }
    send->offset += written;
    send->left -= written;
    send->deadline = now_ms() + TIMEOUT_MS;
    if (!send->left)
        finish_send(send);
}

static void send_payload(void *data, struct wl_proxy *proxy, const char *mime, int32_t fd)
{
    struct owner *owner = data;
    struct source *source = owner->temporary.proxy == proxy ? &owner->temporary : &owner->original;
    for (size_t i = 0; i < source->count; i++) {
        struct payload *item = &source->items[i];
        if (strcmp(mime, item->mime))
            continue;
        for (size_t j = 0; item->size && j < MAX_SENDS; j++) {
            struct transfer *send = &owner->sends[j];
            if (send->out >= 0)
                continue;
            int flags = fcntl(fd, F_GETFL);
            if (flags < 0 || fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0)
                break;
            int input = dup(source->fd);
            if (input < 0)
                break;
            *send = (struct transfer){fd, input, item->start, item->size, now_ms() + TIMEOUT_MS};
            write_payload(send);
            return;
        }
        break;
    }
    close(fd);
}

static void cancelled(void *data, struct wl_proxy *proxy)
{
    struct owner *owner = data;
    struct source *source = owner->temporary.proxy == proxy ? &owner->temporary : &owner->original;
    source->proxy = NULL;
    destroy(proxy);
}

static void (*source_listener[])(void) = {
    (void (*)(void))send_payload, (void (*)(void))cancelled,
};

static int pump(struct owner *owner, int fd, int64_t deadline, bool *ready)
{
    struct wl_display *display = owner->display;
    struct pollfd fds[2 + MAX_SENDS] = {
        {wl_display_get_fd(display), POLLIN, 0}, {fd, POLLIN, 0},
    };
    if (wl_display_dispatch_pending(display) < 0 || owner->finished)
        return -1;
    if (wl_display_flush(display) < 0) {
        if (errno != EAGAIN)
            return -1;
        fds[0].events |= POLLOUT;
    }

    int64_t now = now_ms();
    for (size_t i = 0; i < MAX_SENDS; i++) {
        struct transfer *send = &owner->sends[i];
        if (send->out >= 0 && send->deadline <= now)
            finish_send(send);
        fds[2 + i] = (struct pollfd){send->out, POLLOUT, 0};
        if (send->out >= 0 && (deadline < 0 || send->deadline < deadline))
            deadline = send->deadline;
    }
    int timeout = deadline < 0 ? -1 : deadline <= now ? 0 : (int)(deadline - now);
    if (poll(fds, 2 + MAX_SENDS, timeout) < 0)
        return errno == EINTR ? 0 : -1;
    for (size_t i = 0; i < MAX_SENDS; i++) {
        short events = fds[2 + i].revents;
        if (events & (POLLERR | POLLHUP | POLLNVAL))
            finish_send(&owner->sends[i]);
        else if (events & POLLOUT)
            write_payload(&owner->sends[i]);
    }
    if (fds[0].revents & (POLLIN | POLLHUP | POLLERR | POLLNVAL))
        if (wl_display_dispatch(display) < 0 || owner->finished)
            return -1;
    *ready = fds[1].revents != 0;
    return 0;
}

static void synced(void *data, struct wl_callback *callback, uint32_t serial)
{
    (void)serial;
    *(bool *)data = true;
    wl_callback_destroy(callback);
}

static const struct wl_callback_listener sync_listener = {synced};

static bool sync_display(struct owner *owner, int64_t deadline)
{
    bool done = false, unused = false;
    struct wl_callback *callback = wl_display_sync(owner->display);
    if (!callback)
        return false;
    wl_callback_add_listener(callback, &sync_listener, &done);
    while (!done && now_ms() < deadline)
        if (pump(owner, -1, deadline, &unused) < 0)
            break;
    if (!done)
        wl_callback_destroy(callback);
    return done && !owner->finished && !wl_display_get_error(owner->display);
}

static bool connect_device(struct owner *owner, int64_t deadline)
{
    owner->display = wl_display_connect(NULL);
    if (!owner->display)
        return false;
    struct wl_registry *registry = wl_display_get_registry(owner->display);
    if (!registry)
        return false;
    wl_registry_add_listener(registry, &registry_listener, owner);
    if (!sync_display(owner, deadline) || owner->seats != 1 ||
        (!owner->ext_name && !owner->wlr_name))
        return false;

    struct wl_seat *seat = wl_registry_bind(registry, owner->seat, &wl_seat_interface,
                                            owner->seat_version);
    owner->protocol = owner->ext_name ? &ext : &wlr;
    owner->manager = wl_registry_bind(registry, owner->ext_name ? owner->ext_name : owner->wlr_name,
                                     &owner->protocol->manager,
                                     owner->ext_name ? 1 : owner->wlr_version);
    if (!seat || !owner->manager)
        return false;
    owner->device = wl_proxy_marshal_flags(owner->manager, 1, &owner->protocol->device,
                                           wl_proxy_get_version(owner->manager), 0, NULL, seat);
    if (!owner->device)
        return false;
    wl_proxy_add_listener(owner->device, device_listener, owner);
    return sync_display(owner, deadline) && owner->generation == 1;
}

static bool capture(struct owner *owner, struct payload *item, unsigned generation,
                    off_t *total, off_t limit, int64_t deadline)
{
    int pipefd[2];
    if (pipe2(pipefd, O_CLOEXEC) < 0)
        return false;
    int input = pipefd[0];
    if (fcntl(input, F_SETFL, O_NONBLOCK) < 0) {
        close(input);
        close(pipefd[1]);
        return false;
    }
    wl_proxy_marshal_flags(owner->selection, 0, NULL, 1, 0, item->mime, pipefd[1]);
    close(pipefd[1]);

    bool complete = false;
    item->start = *total;
    while (now_ms() < deadline) {
        bool ready = false;
        if (pump(owner, input, deadline, &ready) < 0 || owner->generation != generation)
            break;
        if (!ready)
            continue;
        char block[BLOCK];
        ssize_t count = read(input, block, sizeof(block));
        if (count < 0 && (errno == EAGAIN || errno == EINTR))
            continue;
        if (count == 0) {
            complete = true;
            item->size = *total - item->start;
            break;
        }
        if (count < 0 || count > limit - *total ||
            write(owner->original.fd, block, (size_t)count) != count)
            break;
        *total += count;
    }
    close(input);
    return complete;
}

static bool snapshot(struct owner *owner, off_t limit, int64_t deadline)
{
    if (owner->invalid || (owner->selection && !owner->count))
        return false;
    owner->original.count = owner->count;
    for (size_t i = 0; i < owner->count; i++)
        owner->original.items[i].mime = owner->names[i];
    owner->count = 0;
    owner->collecting = false;
    if (owner->original.count) {
        /* Unmapped storage keeps idle PSS independent of payload size. */
        owner->original.fd = memfd_create("depose-clipboard-original", MFD_CLOEXEC);
        if (owner->original.fd < 0)
            return false;
    }

    unsigned generation = owner->generation;
    off_t total = 0;
    for (size_t i = 0; i < owner->original.count; i++)
        if (!capture(owner, &owner->original.items[i], generation, &total, limit, deadline))
            return false;
    return sync_display(owner, deadline) && owner->generation == generation;
}

static bool set_selection(struct owner *owner, struct source *source)
{
    if (source->count) {
        source->proxy = wl_proxy_marshal_flags(owner->manager, 0, &owner->protocol->source,
                                               1, 0, NULL);
        if (!source->proxy)
            return false;
        wl_proxy_add_listener(source->proxy, source_listener, owner);
        for (size_t i = 0; i < source->count; i++)
            wl_proxy_marshal_flags(source->proxy, 0, NULL, 1, 0, source->items[i].mime);
    }
    wl_proxy_marshal_flags(owner->device, 0, NULL, wl_proxy_get_version(owner->device),
                           0, source->proxy);
    return true;
}

static bool sending(const struct owner *owner)
{
    for (size_t i = 0; i < MAX_SENDS; i++)
        if (owner->sends[i].out >= 0)
            return true;
    return false;
}

static bool read_transcript(int fd, off_t *size)
{
    static const char hint[] = "secret";
    char block[BLOCK];
    while (true) {
        ssize_t count = read(STDIN_FILENO, block, sizeof(block));
        if (count < 0)
            return false;
        if (!count)
            break;
        ssize_t written = write(fd, block, (size_t)count);
        explicit_bzero(block, (size_t)count);
        if (written != count)
            return false;
        *size += count;
    }
    close(STDIN_FILENO);
    return write(fd, hint, sizeof(hint) - 1) == sizeof(hint) - 1;
}

static bool file_lengths(const char *spec, off_t size, off_t *uri, off_t *gnome)
{
    static const char prefix[] = "file:";
    if (strncmp(spec, prefix, sizeof(prefix) - 1))
        return false;
    char *end;
    errno = 0;
    long long first = strtoll(spec + sizeof(prefix) - 1, &end, 10);
    if (errno || end == spec + sizeof(prefix) - 1 || *end != ':')
        return false;
    const char *rest = end + 1;
    long long second = strtoll(rest, &end, 10);
    if (errno || end == rest || *end || first <= 0 || second <= 0 || first > size ||
        second > size - first || size - first - second <= 0)
        return false;
    *uri = first;
    *gnome = second;
    return true;
}

int main(int argc, char **argv)
{
    if (argc != 4 && argc != 5)
        return 1;
    signal(SIGPIPE, SIG_IGN);

    int control = atoi(argv[1]);
    off_t limit = strtoll(argv[2], NULL, 10), size = 0;
    int text = memfd_create("depose-clipboard-temporary", MFD_CLOEXEC);
    if (text < 0 || !read_transcript(text, &size))
        return 1;
    struct payload original[MAX_FORMATS] = {0};
    struct payload temporary[] = {
        {argv[3], 0, 0}, {"text/plain", 0, size},
        {"text/plain;charset=utf-8", 0, size}, {"x-kde-passwordManagerHint", size, 6},
    };
    off_t uri = 0, gnome = 0;
    if (argc == 5 && !file_lengths(argv[4], size, &uri, &gnome))
        return 1;
    struct payload file[] = {
        {argv[3], 0, 0}, {"text/uri-list", 0, uri},
        {"x-special/gnome-copied-files", uri, gnome},
        {"text/plain", uri + gnome, size - uri - gnome},
        {"text/plain;charset=utf-8", uri + gnome, size - uri - gnome},
    };
    struct owner owner = {
        .collecting = true, .marker = argv[3],
        .original = {.items = original, .fd = -1},
        .temporary = {.items = temporary, .count = sizeof(temporary) / sizeof(*temporary), .fd = text},
    };
    if (argc == 5)
        owner.temporary = (struct source){.items = file, .count = sizeof(file) / sizeof(*file), .fd = text};
    for (size_t i = 0; i < MAX_SENDS; i++)
        owner.sends[i].out = -1;

    int64_t deadline = now_ms() + TIMEOUT_MS;
    if (!connect_device(&owner, deadline) || !snapshot(&owner, limit, deadline))
        return 1;
    if (recv(control, &(char){0}, 1, MSG_DONTWAIT | MSG_PEEK) != -1 || errno != EAGAIN)
        return 1;
    if (!set_selection(&owner, &owner.temporary) ||
        !sync_display(&owner, now_ms() + TIMEOUT_MS))
        return 1;
    if (!owner.temporary.proxy || !owner.temporary_selected)
        return 1;

    bool ready = send(control, "+", 1, MSG_NOSIGNAL) != 1;
    while (!ready && owner.temporary.proxy && owner.temporary_selected)
        if (pump(&owner, control, -1, &ready) < 0)
            return 1;

    /* A sync processes earlier selection changes and cancellation before
     * restoration. Data-control has no conditional set_selection request. */
    deadline = now_ms() + TIMEOUT_MS;
    if (!sync_display(&owner, deadline))
        return 1;
    if (owner.temporary.proxy && owner.temporary_selected) {
        if (!set_selection(&owner, &owner.original) || !sync_display(&owner, deadline))
            return 1;
    }
    destroy(owner.temporary.proxy);
    owner.temporary.proxy = NULL;
    close(text);
    send(control, "R", 1, MSG_NOSIGNAL);
    close(control);

    while (owner.original.proxy || sending(&owner))
        if (pump(&owner, -1, -1, &ready) < 0)
            break;
    return 0;
}
