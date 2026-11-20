#define _GNU_SOURCE
#include <errno.h>
#include <glib.h>
#include <stdbool.h>
#include <json-c/json.h>
#include <math.h>
#include <poll.h>
#include <signal.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include <wayland-client.h>

#include "draw.h"
#include "layer-shell.h"

#define STRIDE (WIDTH * 4)
#define FRAME_BYTES (STRIDE * HEIGHT)
#define FRAME_COUNT 3

struct frame {
    struct wl_buffer *buffer;
    unsigned char *pixels;
    bool busy;
};

struct pill {
    struct wl_compositor *compositor;
    struct wl_shm *shm;
    struct zwlr_layer_shell_v1 *shell;
    struct wl_surface *surface;
    struct zwlr_layer_surface_v1 *layer;
    struct frame frames[FRAME_COUNT];
    unsigned char *pixels;
    unsigned char starting[FRAME_BYTES];
    struct status status;
    bool configured;
    bool dirty;
    unsigned int revision;
    struct frame *caption_frame;
    unsigned int caption_revision;
    pid_t caption_child;
    int caption_fd;
    int64_t repaint_at;
    int64_t hide_at;
};

static int64_t milliseconds(void) {
    struct timespec time;
    clock_gettime(CLOCK_MONOTONIC, &time);
    return (int64_t)time.tv_sec * 1000 + time.tv_nsec / 1000000;
}

static void configure(void *data, struct zwlr_layer_surface_v1 *layer,
                      uint32_t serial, uint32_t width, uint32_t height) {
    (void)width;
    (void)height;
    struct pill *pill = data;
    zwlr_layer_surface_v1_ack_configure(layer, serial);
    pill->configured = true;
    pill->dirty = true;
}

static void hide(struct pill *pill) {
    if (pill->surface) {
        zwlr_layer_surface_v1_destroy(pill->layer);
        wl_surface_destroy(pill->surface);
        pill->surface = NULL;
    }
    pill->configured = false;
    pill->dirty = false;
    pill->revision++;
    pill->repaint_at = 0;
    pill->hide_at = 0;
    pill->status = (struct status){0};
}

static void closed(void *data, struct zwlr_layer_surface_v1 *layer) {
    (void)layer;
    hide(data);
}

static const struct zwlr_layer_surface_v1_listener layer_events = {configure, closed};

static void show(struct pill *pill) {
    pill->surface = wl_compositor_create_surface(pill->compositor);
    pill->layer = zwlr_layer_shell_v1_get_layer_surface(
        pill->shell, pill->surface, NULL, ZWLR_LAYER_SHELL_V1_LAYER_OVERLAY, "depose-dictation");
    zwlr_layer_surface_v1_add_listener(pill->layer, &layer_events, pill);
    zwlr_layer_surface_v1_set_size(pill->layer, WIDTH, HEIGHT);
    zwlr_layer_surface_v1_set_anchor(pill->layer, ZWLR_LAYER_SURFACE_V1_ANCHOR_BOTTOM);
    zwlr_layer_surface_v1_set_margin(pill->layer, 0, 0, 130, 0);
    zwlr_layer_surface_v1_set_keyboard_interactivity(
        pill->layer, ZWLR_LAYER_SURFACE_V1_KEYBOARD_INTERACTIVITY_NONE);
    struct wl_region *region = wl_compositor_create_region(pill->compositor);
    wl_surface_set_input_region(pill->surface, region);
    wl_region_destroy(region);
    wl_surface_commit(pill->surface);
}

static void render(unsigned char *pixels, const struct status *status, int64_t now) {
    cairo_surface_t *image = cairo_image_surface_create_for_data(
        pixels, CAIRO_FORMAT_ARGB32, WIDTH, HEIGHT, STRIDE);
    cairo_t *ctx = cairo_create(image);
    draw(ctx, status, now / 1000.);
    cairo_destroy(ctx);
    cairo_surface_destroy(image);
}

static bool render_caption(struct pill *pill, struct frame *frame) {
    // Keep font discovery and shaping caches in a short-lived child.
    pid_t child = fork();
    if (child == 0) {
        cairo_surface_t *image = cairo_image_surface_create_for_data(
            frame->pixels, CAIRO_FORMAT_ARGB32, WIDTH, HEIGHT, STRIDE);
        cairo_t *ctx = cairo_create(image);
        draw_caption(ctx, pill->status.caption);
        cairo_destroy(ctx);
        cairo_surface_destroy(image);
        _exit(0);
    }
    if (child < 0)
        return false;
    int fd = syscall(SYS_pidfd_open, child, 0);
    if (fd < 0) {
        kill(child, SIGKILL);
        while (waitpid(child, NULL, 0) < 0 && errno == EINTR) {}
        return false;
    }
    pill->caption_fd = fd;
    pill->caption_child = child;
    pill->caption_frame = frame;
    pill->caption_revision = pill->revision;
    return true;
}

static void commit(struct pill *pill, struct frame *frame) {
    wl_surface_attach(pill->surface, frame->buffer, 0, 0);
    wl_surface_damage(pill->surface, 0, 0, WIDTH, HEIGHT);
    wl_surface_commit(pill->surface);
    frame->busy = true;
}

static void finish_caption(struct pill *pill) {
    while (waitpid(pill->caption_child, NULL, 0) < 0 && errno == EINTR) {}
    close(pill->caption_fd);
    pill->caption_fd = -1;
    if (pill->configured && pill->revision == pill->caption_revision)
        commit(pill, pill->caption_frame);
    pill->caption_frame = NULL;
}

static void repaint(struct pill *pill, int64_t now) {
    if (!pill->configured || !pill->dirty)
        return;
    bool caption = pill->status.caption[0];
    if (caption && pill->caption_frame)
        return;
    for (int i = 0; i < FRAME_COUNT; i++) {
        struct frame *frame = &pill->frames[i];
        if (frame->busy || frame == pill->caption_frame)
            continue;
        if (pill->status.phase == STARTING)
            memcpy(frame->pixels, pill->starting, FRAME_BYTES);
        else
            render(frame->pixels, &pill->status, now);
        if (!caption || !render_caption(pill, frame))
            commit(pill, frame);
        pill->dirty = false;
        return;
    }
}

static void released(void *data, struct wl_buffer *buffer) {
    (void)buffer;
    struct frame *frame = data;
    frame->busy = false;
}

static const struct wl_buffer_listener buffer_events = {released};

static bool prepare_frames(struct pill *pill) {
    int fd = memfd_create("depose-pill", MFD_CLOEXEC);
    if (fd < 0)
        return false;
    size_t size = FRAME_COUNT * FRAME_BYTES;
    if (ftruncate(fd, size) < 0) {
        close(fd);
        return false;
    }
    pill->pixels = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (pill->pixels == MAP_FAILED) {
        close(fd);
        return false;
    }
    struct wl_shm_pool *pool = wl_shm_create_pool(pill->shm, fd, size);
    close(fd);
    for (int i = 0; i < FRAME_COUNT; i++) {
        struct frame *frame = &pill->frames[i];
        frame->pixels = pill->pixels + i * FRAME_BYTES;
        frame->buffer = wl_shm_pool_create_buffer(pool, i * FRAME_BYTES, WIDTH, HEIGHT,
                                                  STRIDE, WL_SHM_FORMAT_ARGB8888);
        wl_buffer_add_listener(frame->buffer, &buffer_events, frame);
    }
    wl_shm_pool_destroy(pool);
    render(pill->starting, &(struct status){.phase = STARTING}, 0);
    return true;
}

static void global(void *data, struct wl_registry *registry, uint32_t name,
                   const char *interface, uint32_t version) {
    (void)version;
    struct pill *pill = data;
    if (strcmp(interface, wl_compositor_interface.name) == 0)
        pill->compositor = wl_registry_bind(registry, name, &wl_compositor_interface, 1);
    else if (strcmp(interface, wl_shm_interface.name) == 0)
        pill->shm = wl_registry_bind(registry, name, &wl_shm_interface, 1);
    else if (strcmp(interface, zwlr_layer_shell_v1_interface.name) == 0)
        pill->shell = wl_registry_bind(registry, name, &zwlr_layer_shell_v1_interface, 1);
}

static void remove_global(void *data, struct wl_registry *registry, uint32_t name) {
    (void)data;
    (void)registry;
    (void)name;
}

static const struct wl_registry_listener registry_events = {global, remove_global};

static bool apply(struct pill *pill, struct json_object *packet, int64_t now) {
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
    while (strcmp(name, names[phase]) != 0) {
        if (phase == FAILED)
            return false;
        phase++;
    }
    struct status *status = &pill->status;
    const char *text = "";
    if (json_object_object_get_ex(packet, "text", &value) &&
        json_object_is_type(value, json_type_string) &&
        g_utf8_validate(json_object_get_string(value), -1, NULL))
        text = json_object_get_string(value);
    if (phase == RECORDING) {
        if (status->phase != RECORDING)
            memset(status->levels, 0, sizeof(status->levels));
        if (json_object_object_get_ex(packet, "level", &value) && value) {
            double level = json_object_get_double(value);
            memmove(status->levels, status->levels + 1, (LEVELS - 1) * sizeof(double));
            status->levels[LEVELS - 1] = fmin(1, fmax(0, level));
        } else {
            memset(status->levels, 0, sizeof(status->levels));
        }
    }
    status->phase = phase;
    g_strlcpy(status->caption, text, sizeof(status->caption));
    pill->hide_at = phase == DELIVERED || phase == FAILED ? now + 3500 : 0;
    if (phase != PROCESSING)
        pill->repaint_at = 0;
    else if (!pill->repaint_at)
        pill->repaint_at = now + 70;
    return true;
}

static bool receive(struct pill *pill, int fd, int64_t now) {
    char bytes[PACKET_SIZE];
    bool changed = false;
    for (int i = 0; i < 64; i++) {
        ssize_t size = recv(fd, bytes, sizeof(bytes), MSG_DONTWAIT | MSG_TRUNC);
        if (size < 0) {
            if (errno != EAGAIN && errno != EINTR)
                return false;
            break;
        }
        if (size >= (ssize_t)sizeof(bytes))
            continue;
        bytes[size] = 0;
        struct json_object *packet = json_tokener_parse(bytes);
        changed |= apply(pill, packet, now);
        json_object_put(packet);
    }
    if (changed) {
        pill->revision++;
        if (pill->status.phase == IDLE)
            hide(pill);
        else {
            if (!pill->surface)
                show(pill);
            pill->dirty = true;
        }
    }
    return true;
}

static void run(struct pill *pill, struct wl_display *display, int channel, int parent) {
    struct pollfd fds[] = {
        {.fd = wl_display_get_fd(display), .events = POLLIN},
        {.fd = channel, .events = POLLIN},
        {.fd = parent, .events = POLLIN},
        {.fd = -1, .events = POLLIN},
    };
    for (;;) {
        if (wl_display_dispatch_pending(display) < 0)
            break;
        int64_t now = milliseconds();
        if (pill->hide_at && now >= pill->hide_at)
            hide(pill);
        if (pill->repaint_at && now >= pill->repaint_at) {
            pill->repaint_at = now + 70;
            pill->dirty = true;
        }
        repaint(pill, now);

        if (wl_display_prepare_read(display) != 0)
            continue;
        fds[0].events = POLLIN;
        if (wl_display_flush(display) < 0) {
            if (errno != EAGAIN) {
                wl_display_cancel_read(display);
                break;
            }
            fds[0].events |= POLLOUT;
        }
        int64_t deadline = pill->hide_at ? pill->hide_at : pill->repaint_at;
        fds[3].fd = pill->caption_fd;
        int ready = poll(fds, 4, deadline ? (int)fmax(0, deadline - milliseconds()) : -1);
        if (ready > 0 && fds[0].revents & POLLIN) {
            if (wl_display_read_events(display) < 0)
                break;
        } else {
            wl_display_cancel_read(display);
        }
        if (ready < 0 && errno == EINTR)
            continue;
        if (ready < 0 || fds[2].revents ||
            (fds[0].revents | fds[1].revents) & (POLLERR | POLLHUP | POLLNVAL))
            break;
        if (wl_display_dispatch_pending(display) < 0)
            break;
        if (fds[1].revents & POLLIN && !receive(pill, channel, milliseconds()))
            break;
        if (fds[3].revents)
            finish_caption(pill);
    }
    if (pill->caption_frame) {
        kill(pill->caption_child, SIGKILL);
        pill->configured = false;
        finish_caption(pill);
    }
}

int main(int argc, char **argv) {
    if (argc != 3)
        return 1;
    // A datagram socket does not report peer death.
    int parent = syscall(SYS_pidfd_open, atoi(argv[2]), 0);
    if (parent < 0 || getppid() != atoi(argv[2]))
        return 1;
    struct wl_display *display = wl_display_connect(NULL);
    if (!display)
        return 1;
    struct pill pill = {.caption_fd = -1};
    struct wl_registry *registry = wl_display_get_registry(display);
    wl_registry_add_listener(registry, &registry_events, &pill);
    bool ready = wl_display_roundtrip(display) >= 0 && pill.compositor && pill.shm &&
                 pill.shell && prepare_frames(&pill);
    if (ready) {
        run(&pill, display, atoi(argv[1]), parent);
        munmap(pill.pixels, FRAME_COUNT * FRAME_BYTES);
    }
    wl_display_disconnect(display);
    close(parent);
    return ready ? 0 : 1;
}
