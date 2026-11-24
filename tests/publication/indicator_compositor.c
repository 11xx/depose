#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <wayland-server.h>

#include "fractional-scale.h"
#include "layer-shell.h"
#include "viewporter.h"

enum { WIDTH = 456, HEIGHT = 140, BOTTOM_MARGIN = 104, SERIAL = 41 };

struct output {
    struct wl_global *global;
    struct wl_resource *resource;
    int scale;
};

struct compositor {
    struct wl_display *display;
    struct wl_resource *surface, *layer, *pending, *callback, *buffer, *fractional, *viewport;
    int scale, margin;
    struct output outputs[2];
    bool output_mode, skip_first_present, theme_mode;
    bool configured, acked, input_region, destination, fractional_mode, oversized, closing;
};

static void destroy(struct wl_client *client, struct wl_resource *resource) {
    (void)client;
    wl_resource_destroy(resource);
}

static void attach(struct wl_client *client, struct wl_resource *resource,
                   struct wl_resource *buffer, int32_t x, int32_t y) {
    (void)client;
    assert(x == 0 && y == 0);
    struct compositor *server = wl_resource_get_user_data(resource);
    server->buffer = buffer;
}

static void damage(struct wl_client *client, struct wl_resource *resource,
                   int32_t x, int32_t y, int32_t w, int32_t h) {
    (void)client;
    (void)resource;
    (void)x;
    (void)y;
    (void)w;
    (void)h;
}

static void input_region(struct wl_client *client, struct wl_resource *resource, struct wl_resource *region) {
    (void)client;
    struct compositor *server = wl_resource_get_user_data(resource);
    assert(region);
    server->input_region = true;
}

static void opaque_region(struct wl_client *client, struct wl_resource *resource, struct wl_resource *region) {
    (void)client;
    (void)resource;
    assert(!region);
}

static void forget_callback(struct wl_resource *resource) {
    struct compositor *server = wl_resource_get_user_data(resource);
    if (server->callback == resource)
        server->callback = NULL;
    if (server->pending == resource)
        server->pending = NULL;
}

static void frame(struct wl_client *client, struct wl_resource *resource, uint32_t id) {
    struct compositor *server = wl_resource_get_user_data(resource);
    assert(!server->pending && !server->callback);
    server->pending = wl_resource_create(client, &wl_callback_interface, 1, id);
    assert(server->pending);
    wl_resource_set_implementation(server->pending, NULL, server, forget_callback);
}

static void set_scale(struct wl_client *client, struct wl_resource *resource, int32_t scale) {
    (void)client;
    struct compositor *server = wl_resource_get_user_data(resource);
    server->scale = scale;
}

static void commit(struct wl_client *client, struct wl_resource *resource) {
    (void)client;
    struct compositor *server = wl_resource_get_user_data(resource);
    if (!server->configured) {
        assert(!server->buffer && !server->pending && server->input_region && server->layer);
        assert(server->fractional_mode == server->destination);
        server->configured = true;
        zwlr_layer_surface_v1_send_configure(server->layer, SERIAL, WIDTH, HEIGHT);
        if (server->fractional)
            wp_fractional_scale_v1_send_preferred_scale(server->fractional, server->oversized ? UINT32_MAX : 120);
        else if (server->output_mode)
            wl_surface_send_enter(resource, server->outputs[0].resource);
        else
            wl_surface_send_preferred_buffer_scale(resource, 2);
        puts("show");
        return;
    }
    assert(server->buffer && server->acked);
    struct wl_shm_buffer *buffer = wl_shm_buffer_get(server->buffer);
    assert(buffer && wl_shm_buffer_get_format(buffer) == WL_SHM_FORMAT_ARGB8888);
    int w = wl_shm_buffer_get_width(buffer), h = wl_shm_buffer_get_height(buffer);
    int stride = wl_shm_buffer_get_stride(buffer);
    wl_shm_buffer_begin_access(buffer);
    const unsigned char *pixels = wl_shm_buffer_get_data(buffer);
    unsigned pill = pixels[(h * 80 / HEIGHT) * stride + (w / 2) * 4 + 3];
    unsigned sample = pixels[(h * 80 / HEIGHT) * stride + (w * 185 / WIDTH) * 4 + 2];
    unsigned caption = pixels[(h * 32 / HEIGHT) * stride + (w / 2) * 4 + 3];
    uint32_t caption_hash = 2166136261u;
    for (int y = 0; y < h * 50 / HEIGHT; y++)
        for (int x = 0; x < w * 4; x++)
            caption_hash = (caption_hash ^ pixels[y * stride + x]) * 16777619u;
    for (int x = 0; x < w; x++) {
        assert(pixels[x * 4 + 3] == 0);
        assert(pixels[(h - 1) * stride + x * 4 + 3] == 0);
    }
    for (int y = 0; y < h; y++) {
        assert(pixels[y * stride + 3] == 0);
        assert(pixels[y * stride + (w - 1) * 4 + 3] == 0);
    }
    wl_shm_buffer_end_access(buffer);
    wl_buffer_send_release(server->buffer);
    server->buffer = NULL;
    server->callback = server->pending;
    server->pending = NULL;
    if (server->skip_first_present) {
        // The first accepted commit carries the callback requested by the skipped draw.
        assert(server->callback);
        wl_callback_send_done(server->callback, 0);
        wl_resource_destroy(server->callback);
        server->skip_first_present = false;
        puts("retried");
    }
    printf("present %d %d %d %d %u %u %u", w, h, server->scale, !!server->callback,
           pill, caption, caption_hash);
    if (server->theme_mode)
        printf(" %d %u", server->margin, sample);
    putchar('\n');
}

static void forget_surface(struct wl_resource *resource) {
    struct compositor *server = wl_resource_get_user_data(resource);
    if (server->callback)
        wl_resource_destroy(server->callback);
    if (server->pending)
        wl_resource_destroy(server->pending);
    server->surface = NULL;
    server->buffer = NULL;
    server->configured = server->acked = server->input_region = server->destination = false;
    server->scale = 1;
    if (!server->closing)
        puts("hide");
}

static void destroy_surface(struct wl_client *client, struct wl_resource *resource) {
    struct compositor *server = wl_resource_get_user_data(resource);
    assert(!server->layer && !server->viewport && !server->fractional);
    destroy(client, resource);
}

static void create_surface(struct wl_client *client, struct wl_resource *parent, uint32_t id) {
    struct compositor *server = wl_resource_get_user_data(parent);
    static const struct wl_surface_interface implementation = {
        .destroy = destroy_surface, .attach = attach, .damage = damage, .frame = frame,
        .set_opaque_region = opaque_region, .set_input_region = input_region, .commit = commit,
        .set_buffer_scale = set_scale, .damage_buffer = damage,
    };
    assert(!server->surface);
    server->surface = wl_resource_create(client, &wl_surface_interface, wl_resource_get_version(parent), id);
    assert(server->surface);
    wl_resource_set_implementation(server->surface, &implementation, server, forget_surface);
}

static void create_region(struct wl_client *client, struct wl_resource *parent, uint32_t id) {
    (void)parent;
    static const struct wl_region_interface implementation = {.destroy = destroy};
    struct wl_resource *region = wl_resource_create(client, &wl_region_interface, 1, id);
    assert(region);
    wl_resource_set_implementation(region, &implementation, NULL, NULL);
}

static void bind_compositor(struct wl_client *client, void *data, uint32_t version, uint32_t id) {
    static const struct wl_compositor_interface implementation = {
        .create_surface = create_surface, .create_region = create_region,
    };
    struct wl_resource *resource = wl_resource_create(client, &wl_compositor_interface, version, id);
    assert(resource);
    wl_resource_set_implementation(resource, &implementation, data, NULL);
}

static void forget_output(struct wl_resource *resource) {
    struct output *output = wl_resource_get_user_data(resource);
    output->resource = NULL;
}

static void bind_output(struct wl_client *client, void *data, uint32_t version, uint32_t id) {
    static const struct wl_output_interface implementation = {.release = destroy};
    struct output *output = data;
    assert(!output->resource);
    output->resource = wl_resource_create(client, &wl_output_interface, version, id);
    assert(output->resource);
    wl_resource_set_implementation(output->resource, &implementation, output, forget_output);
    wl_output_send_scale(output->resource, output->scale);
    wl_output_send_done(output->resource);
}

static void layer_size(struct wl_client *client, struct wl_resource *resource, uint32_t w, uint32_t h) {
    (void)client;
    (void)resource;
    assert(w == WIDTH && h == HEIGHT);
}

static void layer_anchor(struct wl_client *client, struct wl_resource *resource, uint32_t anchor) {
    (void)client;
    (void)resource;
    assert(anchor == ZWLR_LAYER_SURFACE_V1_ANCHOR_BOTTOM);
}

static void layer_margin(struct wl_client *client, struct wl_resource *resource,
                         int32_t top, int32_t right, int32_t bottom, int32_t left) {
    (void)client;
    struct compositor *server = wl_resource_get_user_data(resource);
    assert(top == 0 && right == 0 && left == 0);
    assert(server->theme_mode ? bottom >= 0 && bottom <= 400 : bottom == BOTTOM_MARGIN);
    server->margin = bottom;
}

static void layer_keyboard(struct wl_client *client, struct wl_resource *resource, uint32_t keyboard) {
    (void)client;
    (void)resource;
    assert(keyboard == ZWLR_LAYER_SURFACE_V1_KEYBOARD_INTERACTIVITY_NONE);
}

static void layer_ack(struct wl_client *client, struct wl_resource *resource, uint32_t serial) {
    (void)client;
    struct compositor *server = wl_resource_get_user_data(resource);
    assert(serial == SERIAL);
    server->acked = true;
}

static void forget_layer(struct wl_resource *resource) {
    struct compositor *server = wl_resource_get_user_data(resource);
    server->layer = NULL;
}

static void get_layer(struct wl_client *client, struct wl_resource *parent, uint32_t id,
                      struct wl_resource *surface, struct wl_resource *output, uint32_t layer, const char *name) {
    struct compositor *server = wl_resource_get_user_data(parent);
    assert(surface == server->surface && !output && layer == ZWLR_LAYER_SHELL_V1_LAYER_OVERLAY);
    assert(strcmp(name, "depose-dictation") == 0);
    static const struct zwlr_layer_surface_v1_interface implementation = {
        .set_size = layer_size, .set_anchor = layer_anchor, .set_margin = layer_margin,
        .set_keyboard_interactivity = layer_keyboard, .ack_configure = layer_ack, .destroy = destroy,
    };
    server->layer = wl_resource_create(client, &zwlr_layer_surface_v1_interface, 1, id);
    assert(server->layer);
    wl_resource_set_implementation(server->layer, &implementation, server, forget_layer);
}

static void bind_shell(struct wl_client *client, void *data, uint32_t version, uint32_t id) {
    static const struct zwlr_layer_shell_v1_interface implementation = {.get_layer_surface = get_layer};
    struct wl_resource *resource = wl_resource_create(client, &zwlr_layer_shell_v1_interface, version, id);
    assert(resource);
    wl_resource_set_implementation(resource, &implementation, data, NULL);
}

static void forget_fractional(struct wl_resource *resource) {
    struct compositor *server = wl_resource_get_user_data(resource);
    server->fractional = NULL;
}

static void get_fractional(struct wl_client *client, struct wl_resource *parent, uint32_t id,
                           struct wl_resource *surface) {
    struct compositor *server = wl_resource_get_user_data(parent);
    assert(surface == server->surface);
    static const struct wp_fractional_scale_v1_interface implementation = {.destroy = destroy};
    server->fractional = wl_resource_create(client, &wp_fractional_scale_v1_interface, 1, id);
    assert(server->fractional);
    wl_resource_set_implementation(server->fractional, &implementation, server, forget_fractional);
}

static void bind_fractional(struct wl_client *client, void *data, uint32_t version, uint32_t id) {
    static const struct wp_fractional_scale_manager_v1_interface implementation = {
        .destroy = destroy, .get_fractional_scale = get_fractional,
    };
    struct wl_resource *resource = wl_resource_create(client, &wp_fractional_scale_manager_v1_interface, version, id);
    assert(resource);
    wl_resource_set_implementation(resource, &implementation, data, NULL);
}

static void set_destination(struct wl_client *client, struct wl_resource *resource, int32_t w, int32_t h) {
    (void)client;
    struct compositor *server = wl_resource_get_user_data(resource);
    assert(w == WIDTH && h == HEIGHT);
    server->destination = true;
}

static void forget_viewport(struct wl_resource *resource) {
    struct compositor *server = wl_resource_get_user_data(resource);
    server->viewport = NULL;
}

static void get_viewport(struct wl_client *client, struct wl_resource *parent, uint32_t id,
                         struct wl_resource *surface) {
    struct compositor *server = wl_resource_get_user_data(parent);
    assert(surface == server->surface);
    static const struct wp_viewport_interface implementation = {
        .destroy = destroy, .set_destination = set_destination,
    };
    server->viewport = wl_resource_create(client, &wp_viewport_interface, 1, id);
    assert(server->viewport);
    wl_resource_set_implementation(server->viewport, &implementation, server, forget_viewport);
}

static void bind_viewporter(struct wl_client *client, void *data, uint32_t version, uint32_t id) {
    static const struct wp_viewporter_interface implementation = {.destroy = destroy, .get_viewport = get_viewport};
    struct wl_resource *resource = wl_resource_create(client, &wp_viewporter_interface, version, id);
    assert(resource);
    wl_resource_set_implementation(resource, &implementation, data, NULL);
}

static int control(int fd, uint32_t mask, void *data) {
    struct compositor *server = data;
    char command;
    if (mask & (WL_EVENT_ERROR | WL_EVENT_HANGUP) || read(fd, &command, 1) != 1) {
        server->closing = true;
        wl_display_terminate(server->display);
        return 0;
    }
    switch (command) {
    case 'f':
        assert(server->callback);
        wl_callback_send_done(server->callback, 0);
        wl_resource_destroy(server->callback);
        break;
    case 's':
        assert(server->fractional);
        wp_fractional_scale_v1_send_preferred_scale(server->fractional, 180);
        break;
    case 'i':
        assert(!server->fractional && server->surface);
        wl_surface_send_preferred_buffer_scale(server->surface, 1);
        break;
    case 'c':
        assert(server->layer);
        zwlr_layer_surface_v1_send_closed(server->layer);
        wl_display_flush_clients(server->display);
        puts("closed");
        break;
    case 'e':
        assert(server->surface && server->outputs[1].resource);
        wl_surface_send_enter(server->surface, server->outputs[1].resource);
        break;
    case 'l':
        assert(server->surface && server->outputs[1].resource);
        wl_surface_send_leave(server->surface, server->outputs[1].resource);
        break;
    case 'u':
        assert(server->surface && server->outputs[1].resource);
        wl_global_destroy(server->outputs[1].global);
        server->outputs[1].global = NULL;
        // The output object can still appear in events queued with global_remove.
        wl_surface_send_enter(server->surface, server->outputs[1].resource);
        wl_surface_send_leave(server->surface, server->outputs[1].resource);
        break;
    case 'o':
        assert(server->surface && server->outputs[0].resource);
        wl_surface_send_leave(server->surface, server->outputs[0].resource);
        break;
    default:
        assert(false);
    }
    return 0;
}

int main(int argc, char **argv) {
    assert(argc == 2);
    setvbuf(stdout, NULL, _IOLBF, 0);
    struct compositor server = {
        .display = wl_display_create(), .scale = 1,
        .fractional_mode = strcmp(argv[1], "integer") != 0 && strcmp(argv[1], "outputs") != 0,
        .output_mode = strcmp(argv[1], "outputs") == 0,
        .skip_first_present = strcmp(argv[1], "skip") == 0,
        .oversized = strcmp(argv[1], "oversized") == 0,
        .theme_mode = strcmp(argv[1], "theme") == 0,
    };
    assert(server.display && wl_display_init_shm(server.display) == 0);
    assert(wl_global_create(server.display, &wl_compositor_interface, server.output_mode ? 4 : 6,
                            &server, bind_compositor));
    assert(wl_global_create(server.display, &zwlr_layer_shell_v1_interface, 1, &server, bind_shell));
    if (server.output_mode) {
        for (int i = 0; i < 2; i++) {
            struct output *output = &server.outputs[i];
            output->scale = i + 2;
            output->global = wl_global_create(server.display, &wl_output_interface, 3, output, bind_output);
            assert(output->global);
        }
    }
    if (server.fractional_mode) {
        assert(wl_global_create(server.display, &wp_viewporter_interface, 1, &server, bind_viewporter));
        assert(wl_global_create(server.display, &wp_fractional_scale_manager_v1_interface, 1, &server,
                                bind_fractional));
    }
    assert(wl_display_add_socket(server.display, "test") == 0);
    struct wl_event_source *input = wl_event_loop_add_fd(
        wl_display_get_event_loop(server.display), STDIN_FILENO, WL_EVENT_READABLE, control, &server);
    assert(input);
    puts("ready");
    wl_display_run(server.display);
    wl_event_source_remove(input);
    wl_display_destroy_clients(server.display);
    wl_display_destroy(server.display);
}
