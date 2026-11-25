#define VK_USE_PLATFORM_WAYLAND_KHR
#include "customize.h"

#include "fractional-scale.h"
#include "viewporter.h"
#include "xdg-shell.h"

#include <dlfcn.h>
#include <errno.h>
#include <limits.h>
#include <linux/input-event-codes.h>
#include <math.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <umber_vulkan.h>
#include <unistd.h>
#include <wayland-client.h>

enum { SCALE_UNIT = 120 };

struct monitor {
    struct monitor *next;
    struct window *window;
    struct wl_output *proxy;
    uint32_t name;
    int scale;
    bool entered;
};

struct window {
    struct studio *studio;
    struct wl_display *display;
    struct wl_compositor *compositor;
    struct wl_surface *surface;
    struct wl_seat *seat;
    struct wl_pointer *pointer;
    struct wl_keyboard *keyboard;
    struct wl_callback *frame;
    struct xdg_wm_base *shell;
    struct xdg_surface *xdg_surface;
    struct xdg_toplevel *toplevel;
    struct wp_viewporter *viewporter;
    struct wp_viewport *viewport;
    struct wp_fractional_scale_manager_v1 *scales;
    struct wp_fractional_scale_v1 *fractional;
    struct monitor *monitors;
    umber_backend *backend;
    umber *graphics;
    umber_target *target;
    int width, height, pending_width, pending_height, pixel_width, pixel_height;
    int applied_width, applied_height;
    uint32_t fractional_scale, applied_scale, seat_name;
    int preferred_scale;
    float pointer_x, pointer_y;
    bool configured, closed, dirty, retry, shift_left, shift_right;
};

static void shell_ping(void *data, struct xdg_wm_base *shell, uint32_t serial) {
    (void)data;
    xdg_wm_base_pong(shell, serial);
}

static const struct xdg_wm_base_listener shell_events = {.ping = shell_ping};

static void configure(void *data, struct xdg_surface *surface, uint32_t serial) {
    struct window *w = data;
    xdg_surface_ack_configure(surface, serial);
    w->width = w->pending_width;
    w->height = w->pending_height;
    w->configured = w->dirty = true;
}

static const struct xdg_surface_listener xdg_events = {.configure = configure};

static void toplevel_configure(void *data, struct xdg_toplevel *toplevel, int32_t width, int32_t height,
                               struct wl_array *states) {
    (void)toplevel;
    (void)states;
    struct window *w = data;
    w->pending_width = width > 0 ? width : STUDIO_WIDTH;
    w->pending_height = height > 0 ? height : STUDIO_HEIGHT;
}

static void toplevel_close(void *data, struct xdg_toplevel *toplevel) {
    (void)toplevel;
    ((struct window *)data)->closed = true;
}

static void configure_bounds(void *data, struct xdg_toplevel *toplevel, int32_t width, int32_t height) {
    (void)data; (void)toplevel; (void)width; (void)height;
}

static void wm_capabilities(void *data, struct xdg_toplevel *toplevel, struct wl_array *capabilities) {
    (void)data; (void)toplevel; (void)capabilities;
}

static const struct xdg_toplevel_listener toplevel_events = {
    .configure = toplevel_configure, .close = toplevel_close,
    .configure_bounds = configure_bounds, .wm_capabilities = wm_capabilities,
};

static void fractional_change(void *data, struct wp_fractional_scale_v1 *fractional, uint32_t scale) {
    (void)fractional;
    struct window *w = data;
    if (scale) {
        w->fractional_scale = scale;
        w->dirty = true;
    }
}

static const struct wp_fractional_scale_v1_listener fractional_events = {.preferred_scale = fractional_change};

static void surface_output(struct window *w, struct wl_output *proxy, bool entered) {
    for (struct monitor *m = w->monitors; m; m = m->next) {
        if (m->proxy == proxy && m->name) {
            m->entered = entered;
            w->dirty = true;
            break;
        }
    }
}

static void surface_enter(void *data, struct wl_surface *surface, struct wl_output *output) {
    (void)surface;
    surface_output(data, output, true);
}

static void surface_leave(void *data, struct wl_surface *surface, struct wl_output *output) {
    (void)surface;
    surface_output(data, output, false);
}

static void preferred_scale(void *data, struct wl_surface *surface, int32_t scale) {
    (void)surface;
    struct window *w = data;
    w->preferred_scale = scale;
    w->dirty = true;
}

static void preferred_transform(void *data, struct wl_surface *surface, uint32_t transform) {
    (void)data; (void)surface; (void)transform;
}

static const struct wl_surface_listener surface_events = {
    .enter = surface_enter, .leave = surface_leave, .preferred_buffer_scale = preferred_scale,
    .preferred_buffer_transform = preferred_transform,
};

static void output_geometry(void *data, struct wl_output *output, int32_t x, int32_t y,
                            int32_t width, int32_t height, int32_t subpixel, const char *make,
                            const char *model, int32_t transform) {
    (void)data; (void)output; (void)x; (void)y; (void)width; (void)height;
    (void)subpixel; (void)make; (void)model; (void)transform;
}

static void output_mode(void *data, struct wl_output *output, uint32_t flags, int32_t width,
                        int32_t height, int32_t refresh) {
    (void)data; (void)output; (void)flags; (void)width; (void)height; (void)refresh;
}

static void output_done(void *data, struct wl_output *output) {
    (void)data; (void)output;
}

static void output_scale(void *data, struct wl_output *output, int32_t scale) {
    (void)output;
    struct monitor *m = data;
    if (scale > 0) {
        m->scale = scale;
        m->window->dirty |= m->entered;
    }
}

static const struct wl_output_listener output_events = {
    .geometry = output_geometry, .mode = output_mode, .done = output_done, .scale = output_scale,
};

static void pointer_at(struct window *w, wl_fixed_t x, wl_fixed_t y) {
    w->pointer_x = (float)wl_fixed_to_double(x);
    w->pointer_y = (float)wl_fixed_to_double(y);
}

static void pointer_input(struct window *w, int button) {
    if (!w->configured)
        return;
    float scale = fminf(w->width / (float)STUDIO_WIDTH, w->height / (float)STUDIO_HEIGHT);
    float x = (w->width - STUDIO_WIDTH * scale) / 2, y = (w->height - STUDIO_HEIGHT * scale) / 2;
    w->dirty |= studio_pointer(w->studio, (w->pointer_x - x) / scale, (w->pointer_y - y) / scale, button);
}

static void pointer_enter(void *data, struct wl_pointer *pointer, uint32_t serial,
                          struct wl_surface *surface, wl_fixed_t x, wl_fixed_t y) {
    (void)pointer; (void)serial; (void)surface;
    pointer_at(data, x, y);
}

static void pointer_leave(void *data, struct wl_pointer *pointer, uint32_t serial, struct wl_surface *surface) {
    (void)pointer; (void)serial; (void)surface;
    struct window *w = data;
    studio_pointer(w->studio, -1, -1, 0);
    w->dirty = true;
}

static void pointer_motion(void *data, struct wl_pointer *pointer, uint32_t time, wl_fixed_t x, wl_fixed_t y) {
    (void)pointer; (void)time;
    pointer_at(data, x, y);
    pointer_input(data, -1);
}

static void pointer_button(void *data, struct wl_pointer *pointer, uint32_t serial, uint32_t time,
                           uint32_t button, uint32_t state) {
    (void)pointer; (void)serial; (void)time;
    if (button == BTN_LEFT)
        pointer_input(data, state == WL_POINTER_BUTTON_STATE_PRESSED);
}

static void pointer_axis(void *data, struct wl_pointer *pointer, uint32_t time, uint32_t axis, wl_fixed_t value) {
    (void)data; (void)pointer; (void)time; (void)axis; (void)value;
}

static const struct wl_pointer_listener pointer_events = {
    .enter = pointer_enter, .leave = pointer_leave, .motion = pointer_motion,
    .button = pointer_button, .axis = pointer_axis,
};

static void keymap(void *data, struct wl_keyboard *keyboard, uint32_t format, int32_t fd, uint32_t size) {
    (void)data; (void)keyboard; (void)format; (void)size;
    close(fd);
}

static void key_enter(void *data, struct wl_keyboard *keyboard, uint32_t serial,
                      struct wl_surface *surface, struct wl_array *keys) {
    (void)keyboard; (void)serial; (void)surface;
    struct window *w = data;
    uint32_t *key;
    wl_array_for_each(key, keys) {
        w->shift_left |= *key == KEY_LEFTSHIFT;
        w->shift_right |= *key == KEY_RIGHTSHIFT;
    }
}

static void key_leave(void *data, struct wl_keyboard *keyboard, uint32_t serial, struct wl_surface *surface) {
    (void)keyboard; (void)serial; (void)surface;
    struct window *w = data;
    w->shift_left = w->shift_right = false;
}

static void key_change(void *data, struct wl_keyboard *keyboard, uint32_t serial, uint32_t time,
                       uint32_t key, uint32_t state) {
    (void)keyboard; (void)serial; (void)time;
    struct window *w = data;
    bool pressed = state == WL_KEYBOARD_KEY_STATE_PRESSED;
    if (key == KEY_LEFTSHIFT)
        w->shift_left = pressed;
    else if (key == KEY_RIGHTSHIFT)
        w->shift_right = pressed;
    else if (pressed) {
        studio_key(w->studio, key, w->shift_left || w->shift_right);
        w->dirty = true;
    }
}

static void modifiers(void *data, struct wl_keyboard *keyboard, uint32_t serial, uint32_t depressed,
                      uint32_t latched, uint32_t locked, uint32_t group) {
    (void)data; (void)keyboard; (void)serial; (void)depressed; (void)latched; (void)locked; (void)group;
}

static const struct wl_keyboard_listener keyboard_events = {
    .keymap = keymap, .enter = key_enter, .leave = key_leave, .key = key_change, .modifiers = modifiers,
};

static void seat_capabilities(void *data, struct wl_seat *seat, uint32_t capabilities) {
    struct window *w = data;
    if (capabilities & WL_SEAT_CAPABILITY_POINTER) {
        if (!w->pointer) {
            w->pointer = wl_seat_get_pointer(seat);
            wl_pointer_add_listener(w->pointer, &pointer_events, w);
        }
    } else if (w->pointer) {
        studio_pointer(w->studio, -1, -1, 0);
        wl_pointer_destroy(w->pointer);
        w->pointer = NULL;
    }
    if (capabilities & WL_SEAT_CAPABILITY_KEYBOARD) {
        if (!w->keyboard) {
            w->keyboard = wl_seat_get_keyboard(seat);
            wl_keyboard_add_listener(w->keyboard, &keyboard_events, w);
        }
    } else if (w->keyboard) {
        w->shift_left = w->shift_right = false;
        wl_keyboard_destroy(w->keyboard);
        w->keyboard = NULL;
    }
}

static const struct wl_seat_listener seat_events = {.capabilities = seat_capabilities};

static void globals(void *data, struct wl_registry *registry, uint32_t name, const char *interface,
                    uint32_t version) {
    struct window *w = data;
    if (strcmp(interface, wl_compositor_interface.name) == 0)
        w->compositor = wl_registry_bind(registry, name, &wl_compositor_interface, version < 6 ? version : 6);
    else if (strcmp(interface, xdg_wm_base_interface.name) == 0) {
        w->shell = wl_registry_bind(registry, name, &xdg_wm_base_interface, 1);
        xdg_wm_base_add_listener(w->shell, &shell_events, w);
    } else if (strcmp(interface, wp_viewporter_interface.name) == 0)
        w->viewporter = wl_registry_bind(registry, name, &wp_viewporter_interface, 1);
    else if (strcmp(interface, wp_fractional_scale_manager_v1_interface.name) == 0)
        w->scales = wl_registry_bind(registry, name, &wp_fractional_scale_manager_v1_interface, 1);
    else if (strcmp(interface, wl_seat_interface.name) == 0 && !w->seat) {
        w->seat_name = name;
        w->seat = wl_registry_bind(registry, name, &wl_seat_interface, 1);
        wl_seat_add_listener(w->seat, &seat_events, w);
    } else if (strcmp(interface, wl_output_interface.name) == 0 && version >= 2) {
        struct monitor *m = calloc(1, sizeof(*m));
        if (!m)
            return;
        m->next = w->monitors;
        w->monitors = m;
        m->name = name;
        m->window = w;
        m->proxy = wl_registry_bind(registry, name, &wl_output_interface, 2);
        m->scale = 1;
        wl_output_add_listener(m->proxy, &output_events, m);
    }
}

static void remove_global(void *data, struct wl_registry *registry, uint32_t name) {
    (void)registry;
    struct window *w = data;
    if (w->seat && name == w->seat_name) {
        seat_capabilities(w, w->seat, 0);
        wl_seat_destroy(w->seat);
        w->seat = NULL;
    }
    for (struct monitor *m = w->monitors; m; m = m->next) {
        if (m->name == name) {
            m->name = 0;
            w->dirty |= m->entered;
            m->entered = false;
            break;
        }
    }
}

static const struct wl_registry_listener registry_events = {.global = globals, .global_remove = remove_global};

static uint32_t scale_for(const struct window *w) {
    if (w->fractional_scale)
        return w->fractional_scale;
    if (!w->viewport && wl_surface_get_version(w->surface) < WL_SURFACE_SET_BUFFER_SCALE_SINCE_VERSION)
        return SCALE_UNIT;
    int scale = w->preferred_scale > 0 ? w->preferred_scale : 1;
    if (w->preferred_scale <= 0)
        for (const struct monitor *m = w->monitors; m; m = m->next)
            if (m->entered && m->scale > scale)
                scale = m->scale;
    return scale <= INT_MAX / SCALE_UNIT ? (uint32_t)scale * SCALE_UNIT : SCALE_UNIT;
}

static VkSurfaceKHR vk_surface(void *data, VkInstance instance) {
    const struct window *w = data;
    PFN_vkGetInstanceProcAddr get = (PFN_vkGetInstanceProcAddr)dlsym(RTLD_DEFAULT, "vkGetInstanceProcAddr");
    if (!get)
        return VK_NULL_HANDLE;
    PFN_vkCreateWaylandSurfaceKHR create =
        (PFN_vkCreateWaylandSurfaceKHR)get(instance, "vkCreateWaylandSurfaceKHR");
    if (!create)
        return VK_NULL_HANDLE;
    VkWaylandSurfaceCreateInfoKHR info = {.sType = VK_STRUCTURE_TYPE_WAYLAND_SURFACE_CREATE_INFO_KHR,
                                         .display = w->display, .surface = w->surface};
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    return create(instance, &info, NULL, &surface) == VK_SUCCESS ? surface : VK_NULL_HANDLE;
}

static bool resize(struct window *w, char *why, size_t size) {
    uint32_t scale = scale_for(w);
    uint64_t width = ((uint64_t)w->width * scale + SCALE_UNIT / 2) / SCALE_UNIT;
    uint64_t height = ((uint64_t)w->height * scale + SCALE_UNIT / 2) / SCALE_UNIT;
    if (!width || !height || width > INT_MAX || height > INT_MAX)
        return false;
    if (w->width != w->applied_width || w->height != w->applied_height) {
        xdg_surface_set_window_geometry(w->xdg_surface, 0, 0, w->width, w->height);
        if (w->viewport)
            wp_viewport_set_destination(w->viewport, w->width, w->height);
        w->applied_width = w->width;
        w->applied_height = w->height;
    }
    if (scale != w->applied_scale) {
        if (!w->viewport && wl_surface_get_version(w->surface) >= WL_SURFACE_SET_BUFFER_SCALE_SINCE_VERSION)
            wl_surface_set_buffer_scale(w->surface, scale / SCALE_UNIT);
        w->applied_scale = scale;
    }
    if (w->target && (int)width == w->pixel_width && (int)height == w->pixel_height)
        return true;
    w->pixel_width = (int)width;
    w->pixel_height = (int)height;
    if (w->target)
        return umber_target_resize(w->target, (int)width, (int)height);
    VkSurfaceKHR surface = vk_surface(w, umber_vulkan_instance(w->backend));
    if (!surface)
        return false;
    umber_window_options options = {.width = (int)width, .height = (int)height, .vsync = false,
                                    .make_surface = vk_surface, .surface_context = w};
    w->target = umber_window_target(w->backend, surface, &options, why, size);
    return w->target != NULL;
}

static void cancel_frame(struct window *w) {
    if (w->frame) {
        wl_callback_destroy(w->frame);
        w->frame = NULL;
    }
}

static void frame_done(void *data, struct wl_callback *frame, uint32_t time) {
    (void)frame; (void)time;
    struct window *w = data;
    cancel_frame(w);
    w->dirty = true;
}

static const struct wl_callback_listener frame_events = {.done = frame_done};

static bool repaint(struct window *w, char *why, size_t size) {
    if (!w->configured || !w->dirty || w->frame)
        return true;
    if (!resize(w, why, size))
        return false;
    double now = studio_now();
    umber_frame frame = studio_frame(w->studio, w->graphics, w->pixel_width, w->pixel_height,
                                     w->applied_scale / (float)SCALE_UNIT, now);
    bool animated = studio_animate(w->studio, now);
    if (animated && !w->retry) {
        w->frame = wl_surface_frame(w->surface);
        if (!w->frame || wl_callback_add_listener(w->frame, &frame_events, w) < 0)
            return false;
    }
    if (!umber_draw(w->graphics, w->target, &frame, NULL)) {
        snprintf(why, size, "%s", umber_error(w->graphics));
        return false;
    }
    bool presented = umber_vulkan_window_presented(w->target);
    w->dirty = !presented || (w->retry && animated);
    w->retry = !presented;
    if (!presented)
        cancel_frame(w);
    return !umber_vulkan_surface_lost(w->target);
}

static bool dispatch(struct window *w) {
    struct pollfd fd = {.fd = wl_display_get_fd(w->display), .events = POLLIN};
    if (wl_display_prepare_read(w->display) != 0)
        return wl_display_dispatch_pending(w->display) >= 0;
    if (wl_display_flush(w->display) < 0) {
        if (errno != EAGAIN) {
            wl_display_cancel_read(w->display);
            return false;
        }
        fd.events |= POLLOUT;
    }
    int ready = poll(&fd, 1, w->configured && w->dirty && !w->frame ? 16 : -1);
    if (ready > 0 && fd.revents & POLLIN)
        return wl_display_read_events(w->display) >= 0 && wl_display_dispatch_pending(w->display) >= 0;
    wl_display_cancel_read(w->display);
    return ready < 0 ? errno == EINTR : !(fd.revents & (POLLERR | POLLHUP | POLLNVAL));
}

static bool open_window(struct window *w) {
    w->surface = wl_compositor_create_surface(w->compositor);
    if (!w->surface)
        return false;
    wl_surface_add_listener(w->surface, &surface_events, w);
    w->xdg_surface = xdg_wm_base_get_xdg_surface(w->shell, w->surface);
    if (!w->xdg_surface)
        return false;
    xdg_surface_add_listener(w->xdg_surface, &xdg_events, w);
    w->toplevel = xdg_surface_get_toplevel(w->xdg_surface);
    if (!w->toplevel)
        return false;
    xdg_toplevel_add_listener(w->toplevel, &toplevel_events, w);
    xdg_toplevel_set_app_id(w->toplevel, "depose-indicator-customize");
    xdg_toplevel_set_title(w->toplevel, "Dictation indicator");
    xdg_toplevel_set_min_size(w->toplevel, 640, 505);
    if (w->scales && w->viewporter) {
        w->viewport = wp_viewporter_get_viewport(w->viewporter, w->surface);
        w->fractional = wp_fractional_scale_manager_v1_get_fractional_scale(w->scales, w->surface);
        if (!w->viewport || !w->fractional)
            return false;
        wp_fractional_scale_v1_add_listener(w->fractional, &fractional_events, w);
    }
    wl_surface_commit(w->surface);
    return true;
}

static void close_window(struct window *w) {
    cancel_frame(w);
    umber_target_close(w->target);
    umber_close(w->graphics);
    umber_backend_close(w->backend);
    if (w->fractional)
        wp_fractional_scale_v1_destroy(w->fractional);
    if (w->viewport)
        wp_viewport_destroy(w->viewport);
    if (w->toplevel)
        xdg_toplevel_destroy(w->toplevel);
    if (w->xdg_surface)
        xdg_surface_destroy(w->xdg_surface);
    if (w->surface)
        wl_surface_destroy(w->surface);
    if (w->seat) {
        seat_capabilities(w, w->seat, 0);
        wl_seat_destroy(w->seat);
    }
    while (w->monitors) {
        struct monitor *m = w->monitors;
        w->monitors = m->next;
        wl_output_destroy(m->proxy);
        free(m);
    }
    if (w->shell)
        xdg_wm_base_destroy(w->shell);
    if (w->scales)
        wp_fractional_scale_manager_v1_destroy(w->scales);
    if (w->viewporter)
        wp_viewporter_destroy(w->viewporter);
    if (w->compositor)
        wl_compositor_destroy(w->compositor);
}

int studio_window(struct studio *studio) {
    struct window w = {.studio = studio, .pending_width = STUDIO_WIDTH, .pending_height = STUDIO_HEIGHT};
    w.display = wl_display_connect(NULL);
    if (!w.display) {
        fprintf(stderr, "Indicator customizer: cannot connect to Wayland\n");
        return 1;
    }
    int result = 1;
    char why[512] = "Cannot open the Wayland window";
    struct wl_registry *registry = wl_display_get_registry(w.display);
    if (!registry || wl_registry_add_listener(registry, &registry_events, &w) < 0 ||
        wl_display_roundtrip(w.display) < 0 || !w.compositor || !w.shell || !open_window(&w))
        goto done;

    const char *extensions[] = {VK_KHR_SURFACE_EXTENSION_NAME, VK_KHR_WAYLAND_SURFACE_EXTENSION_NAME};
    umber_vulkan_options options = {.frames_in_flight = 2, .cpu_retry = true, .instance_extensions = extensions,
                                    .instance_extension_count = 2};
    w.backend = umber_vulkan_open(&options, why, sizeof(why));
    if (!w.backend)
        goto done;
    w.graphics = studio_graphics(w.backend, why, sizeof(why));
    if (!w.graphics)
        goto done;
    snprintf(why, sizeof(why), "Wayland rendering or connection failed");
    while (!w.closed && studio_running(studio)) {
        if (!repaint(&w, why, sizeof(why)) || !dispatch(&w))
            goto done;
    }
    result = 0;
done:
    if (result)
        fprintf(stderr, "Indicator customizer: %s\n", why);
    close_window(&w);
    if (registry)
        wl_registry_destroy(registry);
    wl_display_flush(w.display);
    wl_display_disconnect(w.display);
    return result;
}
