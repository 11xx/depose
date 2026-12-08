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
#define PRESENT_RETRY_MS 16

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
    struct output *outputs, *removed_outputs;

    struct wl_surface *surface;
    struct zwlr_layer_surface_v1 *layer;
    struct wp_viewport *viewport;
    struct wp_fractional_scale_v1 *fractional;
    struct wl_callback *frame;
    umber_backend *backend;
    umber *graphics;
    umber_target *target;

    struct motion motion;
    struct theme theme;
    struct drawing drawing;
    uint32_t fractional_scale;
    int32_t preferred_scale;
    uint32_t drawn_scale;
    bool configured, dirty, closed, retrying_present;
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

static struct output *find_output(const struct pill *pill, const struct wl_output *proxy) {
    if (!proxy)
        return NULL;
    for (struct output *output = pill->outputs; output; output = output->next)
        if (output->proxy == proxy)
            return output;
    return NULL;
}

static void enter(void *data, struct wl_surface *surface, struct wl_output *proxy) {
    (void)surface;
    struct pill *pill = data;
    struct output *output = find_output(pill, proxy);
    if (output) {
        output->entered = true;
        pill->dirty = true;
    }
}

static void leave(void *data, struct wl_surface *surface, struct wl_output *proxy) {
    (void)surface;
    struct pill *pill = data;
    struct output *output = find_output(pill, proxy);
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

static void free_outputs(struct output **list) {
    while (*list) {
        struct output *output = *list;
        *list = output->next;
        free_output(output);
    }
}

static void remove_global(void *data, struct wl_registry *registry, uint32_t name) {
    (void)registry;
    struct pill *pill = data;
    for (struct output **p = &pill->outputs; *p; p = &(*p)->next) {
        struct output *output = *p;
        if (output->name == name) {
            *p = output->next;
            output->next = pill->removed_outputs;
            pill->removed_outputs = output;
            pill->dirty |= output->entered;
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
    zwlr_layer_surface_v1_set_margin(pill->layer, 0, 0, pill->theme.bottom_margin, 0);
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

static void cancel_frame(struct pill *pill) {
    if (pill->frame) {
        wl_callback_destroy(pill->frame);
        pill->frame = NULL;
    }
}

static void hide(struct pill *pill) {
    cancel_frame(pill);
    umber_target_close(pill->target);
    pill->target = NULL;
    if (pill->fractional) {
        wp_fractional_scale_v1_destroy(pill->fractional);
        pill->fractional = NULL;
    }
    if (pill->viewport) {
        wp_viewport_destroy(pill->viewport);
        pill->viewport = NULL;
    }
    if (pill->layer) {
        zwlr_layer_surface_v1_destroy(pill->layer);
        pill->layer = NULL;
    }
    if (pill->surface) {
        wl_surface_destroy(pill->surface);
        pill->surface = NULL;
    }
    for (struct output *output = pill->outputs; output; output = output->next)
        output->entered = false;
    pill->configured = false;
    pill->dirty = false;
    pill->closed = false;
    pill->retrying_present = false;
    pill->drawn_scale = 0;
    pill->fractional_scale = 0;
    pill->preferred_scale = 0;
    memset(&pill->drawing, 0, sizeof(pill->drawing));
    if (pill->display)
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
    (void)callback;
    (void)timestamp;
    struct pill *pill = data;
    cancel_frame(pill);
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
        if (!pill->theme.reduced_motion)
            pill->motion.appear_from = .35f;
        if (!resize(pill, scale))
            return false;
        now = seconds();
    } else if (scale != pill->drawn_scale && !resize(pill, scale)) {
        return false;
    }
    pill->drawn_scale = scale;
    motion_step(&pill->motion, status, now, &pill->theme);
    umber_frame commands = draw(&pill->drawing, pill->graphics, status, &pill->motion,
                                (float)scale / SCALE_UNIT, now, &pill->theme);

    // Vulkan WSI attaches the callback to the buffer's commit during present.
    bool animated = motion_animated(&pill->motion, status, now, &pill->theme);
    // A canceled callback stays queued at the compositor until the next commit.
    if (animated && !pill->retrying_present) {
        pill->frame = wl_surface_frame(pill->surface);
        if (!pill->frame || wl_callback_add_listener(pill->frame, &frame_events, pill) < 0)
            return false;
    }
    if (!umber_draw(pill->graphics, pill->target, &commands, NULL))
        return false;
    bool presented = umber_vulkan_window_presented(pill->target);
    pill->dirty = !presented || (pill->retrying_present && animated);
    pill->retrying_present = !presented;
    if (!presented)
        cancel_frame(pill);
    return !umber_vulkan_surface_lost(pill->target);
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

static bool open_graphics(struct pill *pill, const umber_face *faces, int face_count) {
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
    pill->graphics = umber_open(pill->backend, faces, face_count, why, sizeof(why));
    if (!pill->graphics && face_count) {
        pill->graphics = umber_open(pill->backend, NULL, 0, why, sizeof(why));
        if (pill->graphics) {
            umber_face usable[MAX_FACES];
            int count = 0;
            for (int i = 0; i < face_count; i++) {
                usable[count] = faces[i];
                usable[count].family = count;
                if (umber_faces(pill->graphics, usable, count + 1))
                    count++;
            }
        }
    }
    return pill->graphics != NULL;
}

static void warmup_graphics(struct pill *pill) {
    // Pre-compile graphics pipelines, text shaping, and glyph atlas out of sight
    // so the first visible dictation frame hits the warm draw path.
    struct theme theme = theme_default_dark();
    theme.reduced_motion = true;
    struct status status = {.phase = STARTING, .caption = "warmup"};
    struct motion motion = {0};
    motion_show(&motion, STARTING, 0);
    motion_step(&motion, &status, 0, &theme);
    umber_frame starting = draw(&pill->drawing, pill->graphics, &status, &motion, 1.0f, 0, &theme);
    (void)umber_prepare(pill->graphics, &starting);

    char why[512];
    umber_target *target = umber_offscreen_target(pill->backend, 16, 16, why, sizeof(why));
    if (target) {
        (void)umber_draw(pill->graphics, target, &starting, NULL);
        status.phase = DELIVERED;
        motion_show(&motion, DELIVERED, 0);
        motion_step(&motion, &status, 0, &theme);
        umber_frame delivered = draw(&pill->drawing, pill->graphics, &status, &motion, 1.0f, 0, &theme);
        (void)umber_prepare(pill->graphics, &delivered);
        (void)umber_draw(pill->graphics, target, &delivered, NULL);
        (void)umber_finish(pill->graphics, NULL);
        umber_target_close(target);
    } else {
        status.phase = DELIVERED;
        motion_show(&motion, DELIVERED, 0);
        motion_step(&motion, &status, 0, &theme);
        umber_frame delivered = draw(&pill->drawing, pill->graphics, &status, &motion, 1.0f, 0, &theme);
        (void)umber_prepare(pill->graphics, &delivered);
    }
    memset(&pill->drawing, 0, sizeof(pill->drawing));
}

enum wake { WAYLAND_ERROR, STOP, CLOSED, AGAIN, STATUS };
enum session_exit { SESSION_HIDE, SESSION_STOP, SESSION_SURFACE_LOST, SESSION_FAILED };
enum { DISPLAY, CHANNEL, OWNER, WATCH_COUNT };

static int dispatch_pending(struct pill *pill) {
    int dispatched = wl_display_dispatch_pending(pill->display);
    // Drain queued surface events while their removed output arguments still have live proxies.
    free_outputs(&pill->removed_outputs);
    return dispatched;
}

static enum wake wait_for_events(struct pill *pill, struct pollfd *fds, int timeout) {
    if (wl_display_prepare_read(pill->display) != 0)
        return dispatch_pending(pill) < 0 ? WAYLAND_ERROR : AGAIN;
    fds[DISPLAY].events = POLLIN;
    if (wl_display_flush(pill->display) < 0) {
        if (errno != EAGAIN) {
            wl_display_cancel_read(pill->display);
            return WAYLAND_ERROR;
        }
        fds[DISPLAY].events |= POLLOUT;
    }
    int ready = poll(fds, WATCH_COUNT, timeout);
    if (ready < 0) {
        int error = errno;
        wl_display_cancel_read(pill->display);
        return error == EINTR ? AGAIN : WAYLAND_ERROR;
    }
    if (fds[DISPLAY].revents & POLLIN) {
        if (wl_display_read_events(pill->display) < 0 || dispatch_pending(pill) < 0)
            return WAYLAND_ERROR;
    } else {
        wl_display_cancel_read(pill->display);
    }
    if (fds[OWNER].revents || fds[CHANNEL].revents & (POLLERR | POLLHUP | POLLNVAL))
        return STOP;
    if (pill->closed)
        return CLOSED;
    if (fds[DISPLAY].revents & (POLLERR | POLLHUP | POLLNVAL))
        return WAYLAND_ERROR;
    return fds[CHANNEL].revents & POLLIN ? STATUS : AGAIN;
}

static int deadline_timeout(double deadline) {
    return deadline ? (int)ceil(fmax(0, deadline - seconds()) * 1000) : -1;
}

static void sync_done(void *data, struct wl_callback *callback, uint32_t timestamp) {
    (void)callback;
    (void)timestamp;
    *(bool *)data = true;
}

static const struct wl_callback_listener sync_events = {sync_done};

static int sync_registry(struct pill *pill, struct pollfd *fds, struct update *update, struct theme *theme,
                         bool wait_while_idle) {
    struct wl_callback *sync = wl_display_sync(pill->display);
    if (!sync)
        return -1;
    bool synced = false;
    bool saw_show = update->status.phase != IDLE;
    int result = -1;
    if (wl_callback_add_listener(sync, &sync_events, &synced) == 0) {
        for (;;) {
            int timeout = deadline_timeout(update->hide_at);
            if ((!wait_while_idle || saw_show) && (update->status.phase == IDLE || timeout == 0)) {
                result = 0;
                break;
            }
            if (synced) {
                result = 1;
                break;
            }
            enum wake wake = wait_for_events(pill, fds, timeout);
            if (wake == STOP) {
                result = 2;
                break;
            }
            if (wake == WAYLAND_ERROR)
                break;
            if (wake == STATUS) {
                int changed = receive(fds[CHANNEL].fd, update, theme, 1);
                if (changed < 0)
                    break;
                if ((changed & STATUS_CHANGED) && update->status.phase != IDLE)
                    saw_show = true;
            }
        }
    }
    wl_callback_destroy(sync);
    return result;
}

static enum session_exit run(struct pill *pill, struct pollfd *fds, struct update *update, struct theme *theme) {
    for (;;) {
        if (dispatch_pending(pill) < 0)
            return SESSION_FAILED;
        if (pill->closed)
            return SESSION_HIDE;
        double now = seconds();
        if (update->hide_at && now >= update->hide_at) {
            update->hide_at = 0;
            motion_visible(&pill->motion, false, now);
            pill->dirty = true;
        }
        double hide_deadline = motion_hide_deadline(&pill->motion);
        if (hide_deadline && (pill->theme.reduced_motion || now >= hide_deadline || !pill->target))
            return SESSION_HIDE;
        if (!repaint(pill, &update->status, now))
            return pill->target && umber_vulkan_surface_lost(pill->target) ? SESSION_SURFACE_LOST : SESSION_FAILED;

        int timeout = deadline_timeout(hide_deadline ? hide_deadline : update->hide_at);
        // A skipped present cannot deliver a frame callback. Retry at a bounded rate.
        if (pill->configured && pill->dirty && !pill->frame &&
            (timeout < 0 || timeout > PRESENT_RETRY_MS))
            timeout = PRESENT_RETRY_MS;
        enum wake wake = wait_for_events(pill, fds, timeout);
        if (wake == STOP)
            return SESSION_STOP;
        if (wake == CLOSED)
            return SESSION_HIDE;
        if (wake == WAYLAND_ERROR)
            return SESSION_FAILED;
        if (wake == STATUS) {
            int changed = receive(fds[CHANNEL].fd, update, theme, 64);
            if (changed < 0)
                return SESSION_STOP;
            if (changed & THEME_CHANGED) {
                if (pill->theme.bottom_margin != theme->bottom_margin)
                    zwlr_layer_surface_v1_set_margin(pill->layer, 0, 0, theme->bottom_margin, 0);
                pill->theme = *theme;
                pill->dirty = true;
            }
            if (changed & STATUS_CHANGED) {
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
}

static void cleanup_pill(struct pill *pill, struct wl_registry *registry) {
    hide(pill);
    umber_close(pill->graphics);
    umber_backend_close(pill->backend);
    free_outputs(&pill->outputs);
    free_outputs(&pill->removed_outputs);
    if (pill->scales)
        wp_fractional_scale_manager_v1_destroy(pill->scales);
    if (pill->viewporter)
        wp_viewporter_destroy(pill->viewporter);
    if (pill->shell)
        wl_proxy_destroy((struct wl_proxy *)pill->shell);
    if (pill->compositor)
        wl_compositor_destroy(pill->compositor);
    if (registry)
        wl_registry_destroy(registry);
    wl_display_flush(pill->display);
    wl_display_disconnect(pill->display);
}

int render(int channel, int parent, struct update update, struct theme *theme, const umber_face *faces, int face_count) {
    struct pill pill = {.display = wl_display_connect(NULL)};
    if (!pill.display)
        return RENDER_FAILED;
    struct wl_registry *registry = wl_display_get_registry(pill.display);
    struct pollfd fds[WATCH_COUNT] = {
        [DISPLAY] = {.fd = wl_display_get_fd(pill.display), .events = POLLIN},
        [CHANNEL] = {.fd = channel, .events = POLLIN},
        [OWNER] = {.fd = parent, .events = POLLIN},
    };
    int result = RENDER_FAILED;
    if (registry && wl_registry_add_listener(registry, &registry_events, &pill) == 0) {
        int synced = sync_registry(&pill, fds, &update, theme, false);
        pill.theme = *theme;
        if (synced == 0 || synced == 2)
            result = RENDER_OK;
        else if (synced > 0 && pill.compositor && pill.shell && show(&pill) &&
                 open_graphics(&pill, faces, face_count)) {
            motion_show(&pill.motion, update.status.phase, seconds());
            enum session_exit exit = run(&pill, fds, &update, theme);
            result = exit == SESSION_FAILED ? RENDER_FAILED : RENDER_OK;
        }
    }
    cleanup_pill(&pill, registry);
    return result;
}

int render_resident(int channel, int parent, const struct update *initial, struct theme *theme,
                    const umber_face *faces, int face_count) {
    struct pill pill = {.display = wl_display_connect(NULL)};
    if (!pill.display)
        return RENDER_FAILED;
    struct wl_registry *registry = wl_display_get_registry(pill.display);
    struct pollfd fds[WATCH_COUNT] = {
        [DISPLAY] = {.fd = wl_display_get_fd(pill.display), .events = POLLIN},
        [CHANNEL] = {.fd = channel, .events = POLLIN},
        [OWNER] = {.fd = parent, .events = POLLIN},
    };
    struct update update = initial ? *initial : (struct update){0};
    int result = RENDER_FAILED;
    if (!registry || wl_registry_add_listener(registry, &registry_events, &pill) != 0) {
        cleanup_pill(&pill, registry);
        return RENDER_FAILED;
    }
    int synced = sync_registry(&pill, fds, &update, theme, true);
    if (synced == 2) {
        cleanup_pill(&pill, registry);
        return RENDER_OK;
    }
    if (synced == 0) {
        cleanup_pill(&pill, registry);
        return RENDER_WAIT_SHOW;
    }
    if (synced < 0 || !pill.compositor || !pill.shell || !open_graphics(&pill, faces, face_count)) {
        cleanup_pill(&pill, registry);
        return RENDER_FAILED;
    }
    warmup_graphics(&pill);
    pill.theme = *theme;
    for (;;) {
        bool running = true;
        while (update.status.phase == IDLE) {
            if (dispatch_pending(&pill) < 0) {
                result = RENDER_FAILED;
                running = false;
                break;
            }
            enum wake wake = wait_for_events(&pill, fds, -1);
            if (wake == STOP) {
                result = RENDER_OK;
                running = false;
                break;
            }
            if (wake == WAYLAND_ERROR) {
                result = RENDER_FAILED;
                running = false;
                break;
            }
            if (wake == STATUS) {
                int changed = receive(fds[CHANNEL].fd, &update, theme, 64);
                if (changed < 0) {
                    result = RENDER_OK;
                    running = false;
                    break;
                }
                if (changed & THEME_CHANGED)
                    pill.theme = *theme;
            }
        }
        if (!running)
            break;
        pill.theme = *theme;
        if (!show(&pill)) {
            result = RENDER_FAILED;
            break;
        }
        motion_show(&pill.motion, update.status.phase, seconds());
        enum session_exit exit = run(&pill, fds, &update, theme);
        hide(&pill);
        if (exit == SESSION_STOP) {
            result = RENDER_OK;
            break;
        }
        if (exit == SESSION_FAILED) {
            result = RENDER_FAILED;
            break;
        }
        if (exit == SESSION_SURFACE_LOST && umber_backend_lost(pill.backend)) {
            result = RENDER_FAILED;
            break;
        }
        update = (struct update){0};
    }
    cleanup_pill(&pill, registry);
    return result;
}
