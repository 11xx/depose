#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <linux/input-event-codes.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <wayland-server.h>

#include "cursor-shape.h"
#include "fractional-scale.h"
#include "layer-shell.h"
#include "viewporter.h"
#include "xdg-shell.h"

enum { WIDTH = 456, HEIGHT = 188, BOTTOM_MARGIN = 104, SERIAL = 41, STUDIO_W = 760, STUDIO_H = 600 };

struct output {
    struct wl_global *global;
    struct wl_resource *resource;
    int scale;
};

struct compositor {
    struct wl_display *display;
    struct wl_resource *surface, *cursor_surface, *cursor_buffer, *layer, *pending, *callback, *buffer;
    struct wl_resource *fractional, *viewport, *xdg_surface, *toplevel, *pointer, *keyboard, *cursor_shape_device;
    int scale, margin;
    uint32_t cursor_shape, cursor_set_count;
    struct output outputs[2];
    bool output_mode, skip_first_present, theme_mode, customizer;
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
    if (!server->configured && server->customizer) {
        assert(!server->buffer && !server->pending && server->toplevel && server->xdg_surface);
        struct wl_array empty;
        wl_array_init(&empty);
        xdg_toplevel_send_configure(server->toplevel, STUDIO_W, STUDIO_H, &empty);
        xdg_surface_send_configure(server->xdg_surface, SERIAL);
        if (server->fractional)
            wp_fractional_scale_v1_send_preferred_scale(server->fractional, 150);
        else
            wl_surface_send_preferred_buffer_scale(resource, 2);
        puts("show");
        server->configured = true;
        wl_array_release(&empty);
        return;
    }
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
    assert(buffer);
    uint32_t format = wl_shm_buffer_get_format(buffer);
    assert(format == WL_SHM_FORMAT_ARGB8888 || (server->customizer && format == WL_SHM_FORMAT_XRGB8888));
    int w = wl_shm_buffer_get_width(buffer), h = wl_shm_buffer_get_height(buffer);
    int stride = wl_shm_buffer_get_stride(buffer);
    if (server->customizer) {
        wl_buffer_send_release(server->buffer);
        server->buffer = NULL;
        server->callback = server->pending;
        server->pending = NULL;
        printf("studio %d %d %d %d\n", w, h, server->scale, !!server->callback);
        return;
    }
    wl_shm_buffer_begin_access(buffer);
    const unsigned char *pixels = wl_shm_buffer_get_data(buffer);
    unsigned pill = pixels[(h * (HEIGHT - 60) / HEIGHT) * stride + (w / 2) * 4 + 3];
    unsigned sample = pixels[(h * (HEIGHT - 60) / HEIGHT) * stride + (w * 185 / WIDTH) * 4 + 2];
    unsigned caption = pixels[(h * (HEIGHT - 108) / HEIGHT) * stride + (w / 2) * 4 + 3];
    uint32_t caption_hash = 2166136261u;
    for (int y = 0; y < h * (HEIGHT - 90) / HEIGHT; y++)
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
    assert(!server->toplevel && !server->xdg_surface);
    destroy(client, resource);
}

static void cursor_attach(struct wl_client *client, struct wl_resource *resource,
                          struct wl_resource *buffer, int32_t x, int32_t y) {
    (void)client;
    assert(x == 0 && y == 0);
    struct compositor *server = wl_resource_get_user_data(resource);
    server->cursor_buffer = buffer;
}

static void cursor_scale(struct wl_client *client, struct wl_resource *resource, int32_t scale) {
    (void)client; (void)resource;
    assert(scale > 0);
}

static void cursor_commit(struct wl_client *client, struct wl_resource *resource) {
    (void)client;
    struct compositor *server = wl_resource_get_user_data(resource);
    if (server->cursor_buffer) {
        wl_buffer_send_release(server->cursor_buffer);
        server->cursor_buffer = NULL;
    }
}

static void forget_cursor_surface(struct wl_resource *resource) {
    struct compositor *server = wl_resource_get_user_data(resource);
    if (server->cursor_surface == resource)
        server->cursor_surface = NULL;
    server->cursor_buffer = NULL;
}

static void create_surface(struct wl_client *client, struct wl_resource *parent, uint32_t id) {
    struct compositor *server = wl_resource_get_user_data(parent);
    static const struct wl_surface_interface implementation = {
        .destroy = destroy_surface, .attach = attach, .damage = damage, .frame = frame,
        .set_opaque_region = opaque_region, .set_input_region = input_region, .commit = commit,
        .set_buffer_scale = set_scale, .damage_buffer = damage,
    };
    static const struct wl_surface_interface cursor_impl = {
        .destroy = destroy, .attach = cursor_attach, .damage = damage, .frame = frame,
        .set_opaque_region = opaque_region, .set_input_region = input_region, .commit = cursor_commit,
        .set_buffer_scale = cursor_scale, .damage_buffer = damage,
    };
    if (server->surface && server->customizer && !server->cursor_surface) {
        server->cursor_surface = wl_resource_create(client, &wl_surface_interface,
                                                    wl_resource_get_version(parent), id);
        assert(server->cursor_surface);
        wl_resource_set_implementation(server->cursor_surface, &cursor_impl, server, forget_cursor_surface);
        return;
    }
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
    assert(w == (server->customizer ? STUDIO_W : WIDTH));
    assert(h == (server->customizer ? STUDIO_H : HEIGHT));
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

static void forget_toplevel(struct wl_resource *resource) {
    struct compositor *server = wl_resource_get_user_data(resource);
    server->toplevel = NULL;
}

static void forget_xdg_surface(struct wl_resource *resource) {
    struct compositor *server = wl_resource_get_user_data(resource);
    server->xdg_surface = NULL;
}

static void set_title(struct wl_client *client, struct wl_resource *resource, const char *title) {
    (void)client;
    (void)resource;
    assert(strcmp(title, "Dictation indicator") == 0);
}

static void set_app_id(struct wl_client *client, struct wl_resource *resource, const char *id) {
    (void)client;
    (void)resource;
    assert(strcmp(id, "depose-indicator-customize") == 0);
}

static void set_min_size(struct wl_client *client, struct wl_resource *resource, int32_t w, int32_t h) {
    (void)client;
    (void)resource;
    assert(w > 0 && h > 0);
}

static void get_toplevel(struct wl_client *client, struct wl_resource *resource, uint32_t id) {
    struct compositor *server = wl_resource_get_user_data(resource);
    static const struct xdg_toplevel_interface implementation = {
        .destroy = destroy, .set_title = set_title, .set_app_id = set_app_id, .set_min_size = set_min_size,
    };
    server->toplevel = wl_resource_create(client, &xdg_toplevel_interface, 1, id);
    assert(server->toplevel);
    wl_resource_set_implementation(server->toplevel, &implementation, server, forget_toplevel);
}

static void geometry(struct wl_client *client, struct wl_resource *resource, int32_t x, int32_t y,
                     int32_t w, int32_t h) {
    (void)client;
    (void)resource;
    assert(x == 0 && y == 0 && w == STUDIO_W && h == STUDIO_H);
}

static void get_xdg_surface(struct wl_client *client, struct wl_resource *resource, uint32_t id,
                            struct wl_resource *surface) {
    struct compositor *server = wl_resource_get_user_data(resource);
    assert(surface == server->surface);
    static const struct xdg_surface_interface implementation = {
        .destroy = destroy, .get_toplevel = get_toplevel, .set_window_geometry = geometry,
        .ack_configure = layer_ack,
    };
    server->xdg_surface = wl_resource_create(client, &xdg_surface_interface, 1, id);
    assert(server->xdg_surface);
    wl_resource_set_implementation(server->xdg_surface, &implementation, server, forget_xdg_surface);
}

static void bind_xdg(struct wl_client *client, void *data, uint32_t version, uint32_t id) {
    static const struct xdg_wm_base_interface implementation = {
        .destroy = destroy, .get_xdg_surface = get_xdg_surface,
    };
    struct wl_resource *resource = wl_resource_create(client, &xdg_wm_base_interface, version, id);
    assert(resource);
    wl_resource_set_implementation(resource, &implementation, data, NULL);
}

static void pointer_set_cursor(struct wl_client *client, struct wl_resource *resource, uint32_t serial,
                               struct wl_resource *surface, int32_t hotspot_x, int32_t hotspot_y) {
    (void)client; (void)hotspot_x; (void)hotspot_y;
    struct compositor *server = wl_resource_get_user_data(resource);
    assert(serial == SERIAL);
    assert(!surface || surface == server->cursor_surface);
    server->cursor_set_count++;
}

static void forget_pointer(struct wl_resource *resource) {
    struct compositor *server = wl_resource_get_user_data(resource);
    if (server->pointer == resource)
        server->pointer = NULL;
}

static void get_pointer(struct wl_client *client, struct wl_resource *resource, uint32_t id) {
    struct compositor *server = wl_resource_get_user_data(resource);
    static const struct wl_pointer_interface implementation = {
        .set_cursor = pointer_set_cursor, .release = destroy,
    };
    server->pointer = wl_resource_create(client, &wl_pointer_interface, 1, id);
    assert(server->pointer);
    wl_resource_set_implementation(server->pointer, &implementation, server, forget_pointer);
}

static void set_cursor_shape(struct wl_client *client, struct wl_resource *resource,
                             uint32_t serial, uint32_t shape) {
    (void)client;
    struct compositor *server = wl_resource_get_user_data(resource);
    assert(serial == SERIAL);
    server->cursor_shape = shape;
}

static void forget_cursor_shape(struct wl_resource *resource) {
    struct compositor *server = wl_resource_get_user_data(resource);
    if (server->cursor_shape_device == resource)
        server->cursor_shape_device = NULL;
}

static void get_cursor_shape_pointer(struct wl_client *client, struct wl_resource *resource,
                                     uint32_t id, struct wl_resource *pointer) {
    struct compositor *server = wl_resource_get_user_data(resource);
    assert(pointer == server->pointer);
    static const struct wp_cursor_shape_device_v1_interface implementation = {
        .destroy = destroy, .set_shape = set_cursor_shape,
    };
    server->cursor_shape_device = wl_resource_create(client, &wp_cursor_shape_device_v1_interface, 1, id);
    assert(server->cursor_shape_device);
    wl_resource_set_implementation(server->cursor_shape_device, &implementation, server, forget_cursor_shape);
}

static void get_cursor_shape_tablet(struct wl_client *client, struct wl_resource *resource,
                                    uint32_t id, struct wl_resource *tool) {
    (void)client; (void)resource; (void)id; (void)tool;
    assert(false);
}

static void bind_cursor_shape(struct wl_client *client, void *data, uint32_t version, uint32_t id) {
    static const struct wp_cursor_shape_manager_v1_interface implementation = {
        .destroy = destroy, .get_pointer = get_cursor_shape_pointer, .get_tablet_tool_v2 = get_cursor_shape_tablet,
    };
    struct wl_resource *resource = wl_resource_create(client, &wp_cursor_shape_manager_v1_interface,
                                                      version < 1 ? version : 1, id);
    assert(resource);
    wl_resource_set_implementation(resource, &implementation, data, NULL);
}

static void get_keyboard(struct wl_client *client, struct wl_resource *resource, uint32_t id) {
    struct compositor *server = wl_resource_get_user_data(resource);
    server->keyboard = wl_resource_create(client, &wl_keyboard_interface, 1, id);
    assert(server->keyboard);
}

static void bind_seat(struct wl_client *client, void *data, uint32_t version, uint32_t id) {
    static const struct wl_seat_interface implementation = {.get_pointer = get_pointer, .get_keyboard = get_keyboard};
    struct wl_resource *resource = wl_resource_create(client, &wl_seat_interface, version, id);
    assert(resource);
    wl_resource_set_implementation(resource, &implementation, data, NULL);
    wl_seat_send_capabilities(resource, WL_SEAT_CAPABILITY_POINTER | WL_SEAT_CAPABILITY_KEYBOARD);
}

static void drag(struct compositor *server, int x, int y, int end_x, int end_y) {
    assert(server->pointer && server->surface);
    wl_pointer_send_enter(server->pointer, SERIAL, server->surface, wl_fixed_from_int(x), wl_fixed_from_int(y));
    wl_pointer_send_button(server->pointer, SERIAL, 0, BTN_LEFT, WL_POINTER_BUTTON_STATE_PRESSED);
    wl_pointer_send_motion(server->pointer, 0, wl_fixed_from_int(end_x), wl_fixed_from_int(end_y));
    wl_pointer_send_button(server->pointer, SERIAL, 0, BTN_LEFT, WL_POINTER_BUTTON_STATE_RELEASED);
    wl_pointer_send_leave(server->pointer, SERIAL, server->surface);
}

static void key(struct compositor *server, uint32_t code) {
    assert(server->keyboard && server->surface);
    wl_keyboard_send_key(server->keyboard, SERIAL, 0, code, WL_KEYBOARD_KEY_STATE_PRESSED);
    wl_keyboard_send_key(server->keyboard, SERIAL, 0, code, WL_KEYBOARD_KEY_STATE_RELEASED);
}

static void keys(struct compositor *server, bool save) {
    struct wl_array empty;
    wl_array_init(&empty);
    wl_keyboard_send_enter(server->keyboard, SERIAL, server->surface, &empty);
    if (save) {
        for (int i = 0; i < 6; i++)
            key(server, KEY_TAB);
        key(server, KEY_ENTER);
    } else {
        key(server, KEY_ESC);
    }
    wl_keyboard_send_leave(server->keyboard, SERIAL, server->surface);
    wl_array_release(&empty);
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
    case 'L': drag(server, 650, 46, 650, 46); break;
    case 'P': drag(server, 111, 320, 111, 320); break;
    case 'D': drag(server, 550, 350, 644, 409); break;
    case 'J': drag(server, 236, 577, 236, 577); break;
    case 'M': drag(server, 418, 577, 418, 577); break;
    case 'N': drag(server, 350, 577, 350, 577); break;
    case 'T': drag(server, 90, 577, 90, 577); break;
    case '0':
        assert(server->pointer && server->surface);
        wl_pointer_send_enter(server->pointer, SERIAL, server->surface,
                              wl_fixed_from_int(10), wl_fixed_from_int(10));
        break;
    case '1':
        assert(server->pointer);
        wl_pointer_send_motion(server->pointer, 0, wl_fixed_from_int(650), wl_fixed_from_int(46));
        break;
    case '2':
        assert(server->pointer);
        wl_pointer_send_motion(server->pointer, 0, wl_fixed_from_int(550), wl_fixed_from_int(350));
        break;
    case '3':
        assert(server->pointer);
        wl_pointer_send_motion(server->pointer, 0, wl_fixed_from_int(200), wl_fixed_from_int(443));
        break;
    case '4':
        assert(server->pointer);
        wl_pointer_send_button(server->pointer, SERIAL, 0, BTN_LEFT, WL_POINTER_BUTTON_STATE_PRESSED);
        break;
    case '5':
        assert(server->pointer);
        wl_pointer_send_button(server->pointer, SERIAL, 0, BTN_LEFT, WL_POINTER_BUTTON_STATE_RELEASED);
        break;
    case '6':
        assert(server->pointer);
        wl_pointer_send_axis(server->pointer, 0, WL_POINTER_AXIS_VERTICAL_SCROLL, wl_fixed_from_int(-15));
        break;
    case '7':
        assert(server->pointer && server->surface);
        wl_pointer_send_leave(server->pointer, SERIAL, server->surface);
        break;
    case 'q':
        printf("cursor %u %u\n", server->cursor_shape, server->cursor_set_count);
        break;
    case 'S': keys(server, true); break;
    case 'X': keys(server, false); break;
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
        .fractional_mode = strcmp(argv[1], "integer") != 0 && strcmp(argv[1], "outputs") != 0 &&
                           strcmp(argv[1], "studio-integer") != 0,
        .customizer = strncmp(argv[1], "studio-", 7) == 0,
        .output_mode = strcmp(argv[1], "outputs") == 0,
        .skip_first_present = strcmp(argv[1], "skip") == 0,
        .oversized = strcmp(argv[1], "oversized") == 0,
        .theme_mode = strcmp(argv[1], "theme") == 0,
    };
    assert(server.display && wl_display_init_shm(server.display) == 0);
    assert(wl_global_create(server.display, &wl_compositor_interface, server.output_mode ? 4 : 6,
                            &server, bind_compositor));
    if (server.customizer) {
        assert(wl_global_create(server.display, &xdg_wm_base_interface, 1, &server, bind_xdg));
        assert(wl_global_create(server.display, &wl_seat_interface, 1, &server, bind_seat));
        if (server.fractional_mode)
            assert(wl_global_create(server.display, &wp_cursor_shape_manager_v1_interface, 1,
                                    &server, bind_cursor_shape));
    } else {
        assert(wl_global_create(server.display, &zwlr_layer_shell_v1_interface, 1, &server, bind_shell));
    }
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
