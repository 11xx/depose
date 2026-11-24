#define _GNU_SOURCE
#define VK_USE_PLATFORM_WAYLAND_KHR
#include "client.h"

#include <dlfcn.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <umber_vulkan.h>
#include <wayland-client.h>

#include "fractional-scale.h"
#include "layer-shell.h"
#include "viewporter.h"

#define SCALE_UNIT 120

struct output {
    struct output *next;
    struct pill *pill;
    struct wl_output *proxy;
    uint32_t name;
    int32_t scale;
    bool entered;
};

struct pill {
    struct wl_display *display;
    struct wl_compositor *compositor;
    struct zwlr_layer_shell_v1 *shell;
    struct wp_viewporter *viewporter;
    struct wp_fractional_scale_manager_v1 *scales;
    struct output *outputs;

    struct wl_surface *surface;
    struct zwlr_layer_surface_v1 *layer;
    struct wp_viewport *viewport;
    struct wp_fractional_scale_v1 *fractional;
    struct wl_callback *frame;
    umber_backend *backend;
    umber *graphics;
    umber_target *target;

    struct motion motion;
    struct drawing drawing;
    uint32_t fractional_scale;
    int32_t preferred_scale;
    uint32_t drawn_scale;
    bool configured, dirty, closed;
};

static void configure(void *data, struct zwlr_layer_surface_v1 *layer,
                      uint32_t serial, uint32_t width, uint32_t height) {
    (void)width;
    (void)height;
    struct pill *pill = data;
    zwlr_layer_surface_v1_ack_configure(layer, serial);
    if (!pill->configured) {
        pill->configured = true;
        pill->dirty = true;
    }
}

static void closed(void *data, struct zwlr_layer_surface_v1 *layer) {
    (void)layer;
    struct pill *pill = data;
    pill->closed = true;
}

static const struct zwlr_layer_surface_v1_listener layer_events = {configure, closed};

static void scale_changed(void *data, struct wp_fractional_scale_v1 *fractional, uint32_t scale) {
    (void)fractional;
    struct pill *pill = data;
    if (scale && scale != pill->fractional_scale) {
        pill->fractional_scale = scale;
        pill->dirty = true;
    }
}

static const struct wp_fractional_scale_v1_listener fractional_events = {scale_changed};

static void enter(void *data, struct wl_surface *surface, struct wl_output *proxy) {
    (void)surface;
    struct pill *pill = data;
    struct output *output = wl_output_get_user_data(proxy);
    if (output) {
        output->entered = true;
        pill->dirty = true;
    }
}

static void leave(void *data, struct wl_surface *surface, struct wl_output *proxy) {
    (void)surface;
    struct pill *pill = data;
    struct output *output = wl_output_get_user_data(proxy);
    if (output) {
        output->entered = false;
        pill->dirty = true;
    }
}

static void preferred_scale(void *data, struct wl_surface *surface, int32_t scale) {
    (void)surface;
    struct pill *pill = data;
    if (scale > 0 && scale != pill->preferred_scale) {
        pill->preferred_scale = scale;
        pill->dirty = true;
    }
}

static void preferred_transform(void *data, struct wl_surface *surface, uint32_t transform) {
    (void)data;
    (void)surface;
    (void)transform;
}

static const struct wl_surface_listener surface_events = {
    .enter = enter, .leave = leave,
    .preferred_buffer_scale = preferred_scale, .preferred_buffer_transform = preferred_transform,
};

static void output_geometry(void *data, struct wl_output *proxy, int32_t x, int32_t y,
                            int32_t width, int32_t height, int32_t subpixel, const char *make,
                            const char *model, int32_t transform) {
    (void)data;
    (void)proxy;
    (void)x;
    (void)y;
    (void)width;
    (void)height;
    (void)subpixel;
    (void)make;
    (void)model;
    (void)transform;
}

static void output_mode(void *data, struct wl_output *proxy, uint32_t flags, int32_t w, int32_t h,
                        int32_t refresh) {
    (void)data;
    (void)proxy;
    (void)flags;
    (void)w;
    (void)h;
    (void)refresh;
}

static void output_done(void *data, struct wl_output *proxy) {
    (void)data;
    (void)proxy;
}

static void output_scale(void *data, struct wl_output *proxy, int32_t scale) {
    (void)proxy;
    struct output *output = data;
    if (scale != output->scale) {
        output->scale = scale;
        output->pill->dirty |= output->entered;
    }
}

static const struct wl_output_listener output_events = {
    .geometry = output_geometry, .mode = output_mode, .done = output_done, .scale = output_scale,
};

static void global(void *data, struct wl_registry *registry, uint32_t name,
                   const char *interface, uint32_t version) {
    struct pill *pill = data;
    if (strcmp(interface, wl_compositor_interface.name) == 0)
        pill->compositor = wl_registry_bind(registry, name, &wl_compositor_interface, version < 6 ? version : 6);
    else if (strcmp(interface, zwlr_layer_shell_v1_interface.name) == 0)
        pill->shell = wl_registry_bind(registry, name, &zwlr_layer_shell_v1_interface, 1);
    else if (strcmp(interface, wp_viewporter_interface.name) == 0)
        pill->viewporter = wl_registry_bind(registry, name, &wp_viewporter_interface, 1);
    else if (strcmp(interface, wp_fractional_scale_manager_v1_interface.name) == 0)
        pill->scales = wl_registry_bind(registry, name, &wp_fractional_scale_manager_v1_interface, 1);
    else if (strcmp(interface, wl_output_interface.name) == 0 && version >= 2) {
        struct output *output = calloc(1, sizeof(*output));
        if (!output)
            return;
        output->proxy = wl_registry_bind(registry, name, &wl_output_interface, version < 3 ? version : 3);
        if (!output->proxy) {
            free(output);
            return;
        }
        output->pill = pill;
        output->name = name;
        output->scale = 1;
        output->next = pill->outputs;
        pill->outputs = output;
        wl_output_add_listener(output->proxy, &output_events, output);
    }
}

static void free_output(struct output *output) {
    if (wl_output_get_version(output->proxy) >= WL_OUTPUT_RELEASE_SINCE_VERSION)
        wl_output_release(output->proxy);
    else
        wl_output_destroy(output->proxy);
    free(output);
}

static void remove_global(void *data, struct wl_registry *registry, uint32_t name) {
    (void)registry;
    struct pill *pill = data;
    for (struct output **p = &pill->outputs; *p; p = &(*p)->next) {
        struct output *output = *p;
        if (output->name == name) {
            *p = output->next;
            pill->dirty |= output->entered;
            free_output(output);
            break;
        }
    }
}

static const struct wl_registry_listener registry_events = {global, remove_global};

static bool show(struct pill *pill) {
    pill->surface = wl_compositor_create_surface(pill->compositor);
    if (!pill->surface)
        return false;
    wl_surface_add_listener(pill->surface, &surface_events, pill);
    pill->layer = zwlr_layer_shell_v1_get_layer_surface(
        pill->shell, pill->surface, NULL, ZWLR_LAYER_SHELL_V1_LAYER_OVERLAY, "depose-dictation");
    if (!pill->layer)
        return false;
    zwlr_layer_surface_v1_add_listener(pill->layer, &layer_events, pill);
    zwlr_layer_surface_v1_set_size(pill->layer, WIDTH, HEIGHT);
    zwlr_layer_surface_v1_set_anchor(pill->layer, ZWLR_LAYER_SURFACE_V1_ANCHOR_BOTTOM);
    zwlr_layer_surface_v1_set_margin(pill->layer, 0, 0, 130, 0);
    zwlr_layer_surface_v1_set_keyboard_interactivity(
        pill->layer, ZWLR_LAYER_SURFACE_V1_KEYBOARD_INTERACTIVITY_NONE);

    struct wl_region *region = wl_compositor_create_region(pill->compositor);
    if (!region)
        return false;
    wl_surface_set_input_region(pill->surface, region);
    wl_region_destroy(region);

    if (pill->scales && pill->viewporter) {
        pill->viewport = wp_viewporter_get_viewport(pill->viewporter, pill->surface);
        pill->fractional = wp_fractional_scale_manager_v1_get_fractional_scale(pill->scales, pill->surface);
        if (!pill->viewport || !pill->fractional)
            return false;
        wp_viewport_set_destination(pill->viewport, WIDTH, HEIGHT);
        wp_fractional_scale_v1_add_listener(pill->fractional, &fractional_events, pill);
    }
    wl_surface_commit(pill->surface);
    return wl_display_flush(pill->display) >= 0 || errno == EAGAIN;
}

static void hide(struct pill *pill) {
    if (pill->frame)
        wl_callback_destroy(pill->frame);
    umber_target_close(pill->target);
    if (pill->fractional)
        wp_fractional_scale_v1_destroy(pill->fractional);
    if (pill->viewport)
        wp_viewport_destroy(pill->viewport);
    if (pill->layer)
        zwlr_layer_surface_v1_destroy(pill->layer);
    if (pill->surface)
        wl_surface_destroy(pill->surface);
    wl_display_flush(pill->display);
}

static VkSurfaceKHR make_surface(void *data, VkInstance instance) {
    const struct pill *pill = data;
    PFN_vkGetInstanceProcAddr entry = (PFN_vkGetInstanceProcAddr)dlsym(RTLD_DEFAULT, "vkGetInstanceProcAddr");
    if (!entry)
        return VK_NULL_HANDLE;
    PFN_vkCreateWaylandSurfaceKHR create =
        (PFN_vkCreateWaylandSurfaceKHR)entry(instance, "vkCreateWaylandSurfaceKHR");
    if (!create)
        return VK_NULL_HANDLE;
    VkWaylandSurfaceCreateInfoKHR info = {
        .sType = VK_STRUCTURE_TYPE_WAYLAND_SURFACE_CREATE_INFO_KHR,
        .display = pill->display,
        .surface = pill->surface,
    };
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    return create(instance, &info, NULL, &surface) == VK_SUCCESS ? surface : VK_NULL_HANDLE;
}

static uint32_t scale_for(const struct pill *pill) {
    if (pill->fractional_scale)
        return pill->fractional_scale;
    if (!pill->viewport && wl_surface_get_version(pill->surface) < WL_SURFACE_SET_BUFFER_SCALE_SINCE_VERSION)
        return SCALE_UNIT;
    int32_t scale = pill->preferred_scale;
    if (!scale) {
        scale = 1;
        for (struct output *output = pill->outputs; output; output = output->next)
            if (output->entered && output->scale > scale)
                scale = output->scale;
    }
    return scale <= INT_MAX / SCALE_UNIT ? (uint32_t)scale * SCALE_UNIT : SCALE_UNIT;
}

static void frame_done(void *data, struct wl_callback *callback, uint32_t timestamp) {
    (void)timestamp;
    struct pill *pill = data;
    wl_callback_destroy(callback);
    pill->frame = NULL;
    pill->dirty = true;
}

static const struct wl_callback_listener frame_events = {frame_done};

static bool resize(struct pill *pill, uint32_t scale) {
    uint64_t w = ((uint64_t)WIDTH * scale + SCALE_UNIT / 2) / SCALE_UNIT;
    uint64_t h = ((uint64_t)HEIGHT * scale + SCALE_UNIT / 2) / SCALE_UNIT;
    if (!w || !h || w > INT_MAX || h > INT_MAX)
        return false;
    if (!pill->viewport && wl_surface_get_version(pill->surface) >= WL_SURFACE_SET_BUFFER_SCALE_SINCE_VERSION)
        wl_surface_set_buffer_scale(pill->surface, scale / SCALE_UNIT);
    if (pill->target)
        return umber_target_resize(pill->target, w, h);

    const umber_window_options options = {
        .width = w, .height = h, .transparent = true, .vsync = false,
        .make_surface = make_surface, .surface_context = pill,
    };
    VkSurfaceKHR surface = make_surface(pill, umber_vulkan_instance(pill->backend));
    if (!surface)
        return false;
    char why[512];
    pill->target = umber_window_target(pill->backend, surface, &options, why, sizeof(why));
    return pill->target && umber_vulkan_window_alpha(pill->target);
}

static bool repaint(struct pill *pill, const struct status *status, double now) {
    if (!pill->configured || !pill->dirty || pill->frame)
        return true;
    uint32_t scale = scale_for(pill);
    if (!pill->drawn_scale) {
        motion_show(&pill->motion, pill->motion.phase, now);
        if (!resize(pill, scale))
            return false;
        now = seconds();
    } else if (scale != pill->drawn_scale && !resize(pill, scale)) {
        return false;
    }
    pill->drawn_scale = scale;
    motion_step(&pill->motion, status, now);
    umber_frame commands = draw(&pill->drawing, pill->graphics, status, &pill->motion,
                                (float)scale / SCALE_UNIT, now);

    // Vulkan WSI attaches the callback to the buffer's commit during present.
    if (motion_animated(&pill->motion, status, now)) {
        pill->frame = wl_surface_frame(pill->surface);
        if (!pill->frame || wl_callback_add_listener(pill->frame, &frame_events, pill) < 0)
            return false;
    }
    pill->dirty = false;
    return umber_draw(pill->graphics, pill->target, &commands, NULL) &&
           !umber_vulkan_surface_lost(pill->target);
}

static bool make_directory(const char *path) {
    struct stat info;
    return mkdir(path, 0700) == 0 || (errno == EEXIST && stat(path, &info) == 0 && S_ISDIR(info.st_mode));
}

static const char *cache_dir(char *path, size_t capacity) {
    const char *base = getenv("XDG_CACHE_HOME");
    int length;
    if (base && base[0] == '/')
        length = snprintf(path, capacity, "%s", base);
    else {
        const char *home = getenv("HOME");
        if (!home || home[0] != '/')
            return NULL;
        length = snprintf(path, capacity, "%s/.cache", home);
    }
    const char suffix[] = "/depose/umber";
    if (length < 0 || (size_t)length + sizeof(suffix) > capacity)
        return NULL;
    memcpy(path + length, suffix, sizeof(suffix));
    for (char *slash = path + 1; (slash = strchr(slash, '/')) != NULL; slash++) {
        if (slash[-1] == '/')
            continue;
        *slash = '\0';
        bool made = make_directory(path);
        *slash = '/';
        if (!made)
            return NULL;
    }
    return make_directory(path) ? path : NULL;
}

static bool open_graphics(struct pill *pill, const struct font *font) {
    char why[512], path[PATH_MAX];
    if (!umber_vulkan_load(why, sizeof(why)))
        return false;
    const char *const extensions[] = {VK_KHR_SURFACE_EXTENSION_NAME, VK_KHR_WAYLAND_SURFACE_EXTENSION_NAME};
    const umber_vulkan_options options = {
        .frames_in_flight = 2, .cpu_retry = true,
        .instance_extensions = extensions,
        .instance_extension_count = sizeof(extensions) / sizeof(extensions[0]),
        .pipeline_cache_dir = cache_dir(path, sizeof(path)),
    };
    pill->backend = umber_vulkan_open(&options, why, sizeof(why));
    if (!pill->backend)
        return false;
    const umber_face face = {.path = font->path, .weight = 400, .index = font->index};
    pill->graphics = umber_open(pill->backend, &face, font->path[0] ? 1 : 0, why, sizeof(why));
    if (!pill->graphics && font->path[0])
        pill->graphics = umber_open(pill->backend, NULL, 0, why, sizeof(why));
    if (!pill->graphics)
        return false;

    struct motion preview;
    motion_show(&preview, STARTING, 0);
    motion_phase(&preview, DELIVERED, .15);
    const struct status sample = {.phase = DELIVERED, .caption = "Dictation"};
    umber_frame commands = draw(&pill->drawing, pill->graphics, &sample, &preview, 1, .2);
    return umber_prepare(pill->graphics, &commands);
}

static int run(struct pill *pill, int channel, int parent, struct update *update) {
    struct pollfd fds[] = {
        {.fd = wl_display_get_fd(pill->display), .events = POLLIN},
        {.fd = channel, .events = POLLIN},
        {.fd = parent, .events = POLLIN},
    };
    for (;;) {
        if (wl_display_dispatch_pending(pill->display) < 0 || pill->closed)
            break;
        double now = seconds();
        if (update->hide_at && now >= update->hide_at) {
            update->hide_at = 0;
            motion_visible(&pill->motion, false, now);
            pill->dirty = true;
        }
        double hide = motion_hide_deadline(&pill->motion);
        if (hide && (now >= hide || !pill->target))
            break;
        if (!repaint(pill, &update->status, now))
            return pill->target && umber_vulkan_surface_lost(pill->target) ? 0 : 1;

        if (wl_display_prepare_read(pill->display) != 0)
            continue;
        fds[0].events = POLLIN;
        if (wl_display_flush(pill->display) < 0) {
            if (errno != EAGAIN) {
                wl_display_cancel_read(pill->display);
                break;
            }
            fds[0].events |= POLLOUT;
        }
        double deadline = hide ? hide : update->hide_at;
        int timeout = deadline ? (int)ceil(fmax(0, deadline - seconds()) * 1000) : -1;
        int ready = poll(fds, 3, timeout);
        if (ready > 0 && fds[0].revents & POLLIN) {
            if (wl_display_read_events(pill->display) < 0)
                break;
        } else {
            wl_display_cancel_read(pill->display);
        }
        if (ready < 0 && errno == EINTR)
            continue;
        if (ready < 0 || fds[2].revents ||
            (fds[0].revents | fds[1].revents) & (POLLERR | POLLHUP | POLLNVAL))
            break;
        if (fds[1].revents & POLLIN) {
            int changed = receive(channel, update, 64);
            if (changed < 0)
                break;
            if (changed) {
                enum phase phase = update->status.phase;
                now = seconds();
                if (!pill->frame && !pill->dirty)
                    pill->motion.last_frame = now;
                motion_phase(&pill->motion, phase, now);
                motion_visible(&pill->motion, phase != IDLE, now);
                pill->dirty = true;
            }
        }
    }
    return 0;
}

int render(int channel, int parent, struct update update, const struct font *font) {
    struct pill pill = {.display = wl_display_connect(NULL)};
    if (!pill.display)
        return 1;
    struct wl_registry *registry = wl_display_get_registry(pill.display);
    int result = 1;
    if (registry && wl_registry_add_listener(registry, &registry_events, &pill) == 0 &&
        wl_display_roundtrip(pill.display) >= 0 && pill.compositor && pill.shell &&
        show(&pill) && open_graphics(&pill, font)) {
        motion_show(&pill.motion, update.status.phase, seconds());
        result = run(&pill, channel, parent, &update);
    }
    hide(&pill);
    umber_close(pill.graphics);
    umber_backend_close(pill.backend);
    while (pill.outputs) {
        struct output *output = pill.outputs;
        pill.outputs = output->next;
        free_output(output);
    }
    if (pill.scales)
        wp_fractional_scale_manager_v1_destroy(pill.scales);
    if (pill.viewporter)
        wp_viewporter_destroy(pill.viewporter);
    if (pill.shell)
        wl_proxy_destroy((struct wl_proxy *)pill.shell);
    if (pill.compositor)
        wl_compositor_destroy(pill.compositor);
    if (registry)
        wl_registry_destroy(registry);
    wl_display_flush(pill.display);
    wl_display_disconnect(pill.display);
    return result;
}
