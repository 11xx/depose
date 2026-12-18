#define _GNU_SOURCE
#define VK_USE_PLATFORM_WAYLAND_KHR
#include "client.h"

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <umber-shell/layer.h>
#include <umber_vulkan.h>

#define PRESENT_RETRY_MS 16

struct pill {
    ush_layer *layer;
    ush_layer_surface *surface;
    umber_backend *backend;
    umber *graphics;
    umber_target *target;

    struct motion motion;
    struct theme theme;
    struct drawing drawing;
    uint32_t drawn_scale;
    bool retrying_present;
};

static bool show(struct pill *pill) {
    ush_layer_surface_config cfg = ush_layer_surface_config_default();
    cfg.namespace_name = "depose-dictation";
    cfg.plane = USH_LAYER_OVERLAY;
    cfg.anchor = USH_LAYER_ANCHOR_BOTTOM;
    cfg.margins.bottom = pill->theme.bottom_margin;
    cfg.width = WIDTH;
    cfg.height = HEIGHT;
    cfg.keyboard = USH_LAYER_KEYBOARD_NONE;
    cfg.input_mode = USH_LAYER_INPUT_NONE;
    return ush_layer_surface_open(pill->layer, &cfg, &pill->surface) == USH_OK;
}

static void hide(struct pill *pill) {
    if (pill->surface != NULL) {
        ush_layer_surface_cancel_frame(pill->surface);
    }
    umber_target_close(pill->target);
    pill->target = NULL;
    ush_layer_surface_close(pill->surface);
    pill->surface = NULL;
    pill->retrying_present = false;
    pill->drawn_scale = 0;
    memset(&pill->drawing, 0, sizeof(pill->drawing));
    if (pill->layer != NULL) {
        (void)ush_layer_flush(pill->layer);
    }
}

static bool resize(struct pill *pill, uint32_t scale) {
    if (pill->target != NULL) {
        return ush_layer_surface_resize_umber_target(pill->surface, pill->target, scale) == USH_OK;
    }
    if (ush_layer_surface_open_umber_target(pill->surface, pill->backend, true, false, scale, &pill->target) != USH_OK) {
        return false;
    }
    return pill->target != NULL && umber_vulkan_window_alpha(pill->target);
}

static bool repaint(struct pill *pill, const struct status *status, double now) {
    if (!ush_layer_surface_is_configured(pill->surface) || !ush_layer_surface_is_dirty(pill->surface) ||
        ush_layer_surface_frame_pending(pill->surface)) {
        return true;
    }
    uint32_t scale = ush_layer_surface_scale_num(pill->surface);
    if (!pill->drawn_scale) {
        motion_show(&pill->motion, pill->motion.phase, now);
        if (!pill->theme.reduced_motion) {
            pill->motion.appear_from = .35f;
        }
        if (!resize(pill, scale)) {
            return false;
        }
        now = seconds();
    } else if (scale != pill->drawn_scale && !resize(pill, scale)) {
        return false;
    }
    pill->drawn_scale = scale;
    motion_step(&pill->motion, status, now, &pill->theme);
    umber_frame commands = draw(&pill->drawing, pill->graphics, status, &pill->motion,
                                (float)scale / (float)USH_LAYER_SCALE_UNIT, now, &pill->theme);

    bool animated = motion_animated(&pill->motion, status, now, &pill->theme);
    if (animated && !pill->retrying_present) {
        if (ush_layer_surface_request_frame(pill->surface) != USH_OK) {
            return false;
        }
    }
    if (!umber_draw(pill->graphics, pill->target, &commands, NULL)) {
        return false;
    }
    bool presented = umber_vulkan_window_presented(pill->target);
    if (!presented || (pill->retrying_present && animated)) {
        ush_layer_surface_mark_dirty(pill->surface);
    } else {
        ush_layer_surface_clear_dirty(pill->surface);
    }
    pill->retrying_present = !presented;
    if (!presented) {
        ush_layer_surface_cancel_frame(pill->surface);
    }
    return !umber_vulkan_surface_lost(pill->target);
}

static bool make_directory(const char *path) {
    struct stat info;
    return mkdir(path, 0700) == 0 || (errno == EEXIST && stat(path, &info) == 0 && S_ISDIR(info.st_mode));
}

static const char *cache_dir(char *path, size_t capacity) {
    const char *base = getenv("XDG_CACHE_HOME");
    int length;
    if (base && base[0] == '/') {
        length = snprintf(path, capacity, "%s", base);
    } else {
        const char *home = getenv("HOME");
        if (!home || home[0] != '/') {
            return NULL;
        }
        length = snprintf(path, capacity, "%s/.cache", home);
    }
    const char suffix[] = "/depose/umber";
    if (length < 0 || (size_t)length + sizeof(suffix) > capacity) {
        return NULL;
    }
    memcpy(path + length, suffix, sizeof(suffix));
    for (char *slash = path + 1; (slash = strchr(slash, '/')) != NULL; slash++) {
        if (slash[-1] == '/') {
            continue;
        }
        *slash = '\0';
        bool made = make_directory(path);
        *slash = '/';
        if (!made) {
            return NULL;
        }
    }
    return make_directory(path) ? path : NULL;
}

static bool open_graphics(struct pill *pill, const umber_face *faces, int face_count) {
    char why[512], path[PATH_MAX];
    if (!umber_vulkan_load(why, sizeof(why))) {
        return false;
    }
    const char *const extensions[] = {VK_KHR_SURFACE_EXTENSION_NAME, VK_KHR_WAYLAND_SURFACE_EXTENSION_NAME};
    const umber_vulkan_options options = {
        .frames_in_flight = 2,
        .cpu_retry = true,
        .instance_extensions = extensions,
        .instance_extension_count = sizeof(extensions) / sizeof(extensions[0]),
        .pipeline_cache_dir = cache_dir(path, sizeof(path)),
    };
    pill->backend = umber_vulkan_open(&options, why, sizeof(why));
    if (!pill->backend) {
        return false;
    }
    pill->graphics = umber_open(pill->backend, faces, face_count, why, sizeof(why));
    if (!pill->graphics && face_count) {
        pill->graphics = umber_open(pill->backend, NULL, 0, why, sizeof(why));
        if (pill->graphics) {
            umber_face usable[MAX_FACES];
            int count = 0;
            for (int i = 0; i < face_count; i++) {
                usable[count] = faces[i];
                usable[count].family = count;
                if (umber_faces(pill->graphics, usable, count + 1)) {
                    count++;
                }
            }
        }
    }
    return pill->graphics != NULL;
}

static void warmup_graphics(struct pill *pill) {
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

static enum wake wait_for_events(struct pill *pill, struct pollfd *fds, int timeout) {
    if (ush_layer_prepare_read(pill->layer) != USH_OK) {
        return ush_layer_dispatch(pill->layer) != USH_OK ? WAYLAND_ERROR : AGAIN;
    }
    fds[DISPLAY].events = POLLIN;
    ush_status flush_status = ush_layer_flush(pill->layer);
    if (flush_status == USH_ERR_IO) {
        ush_layer_cancel_read(pill->layer);
        return WAYLAND_ERROR;
    }
    if (flush_status == USH_ERR_BUSY) {
        fds[DISPLAY].events |= POLLOUT;
    }
    int ready = poll(fds, WATCH_COUNT, timeout);
    if (ready < 0) {
        int error = errno;
        ush_layer_cancel_read(pill->layer);
        return error == EINTR ? AGAIN : WAYLAND_ERROR;
    }
    if (fds[DISPLAY].revents & POLLIN) {
        if (ush_layer_read_events(pill->layer) != USH_OK || ush_layer_dispatch(pill->layer) != USH_OK) {
            return WAYLAND_ERROR;
        }
    } else {
        ush_layer_cancel_read(pill->layer);
    }
    if (fds[OWNER].revents || (fds[CHANNEL].revents & (POLLERR | POLLHUP | POLLNVAL))) {
        return STOP;
    }
    if (pill->surface != NULL && ush_layer_surface_is_closed(pill->surface)) {
        return CLOSED;
    }
    if (fds[DISPLAY].revents & (POLLERR | POLLHUP | POLLNVAL)) {
        return WAYLAND_ERROR;
    }
    return (fds[CHANNEL].revents & POLLIN) ? STATUS : AGAIN;
}

static int deadline_timeout(double deadline) {
    return deadline ? (int)ceil(fmax(0, deadline - seconds()) * 1000) : -1;
}

static int sync_registry(struct pill *pill, struct pollfd *fds, struct update *update, struct theme *theme,
                         bool wait_while_idle) {
    if (ush_layer_request_sync(pill->layer) != USH_OK) {
        return -1;
    }
    bool saw_show = update->status.phase != IDLE;
    int result = -1;
    for (;;) {
        int timeout = deadline_timeout(update->hide_at);
        if ((!wait_while_idle || saw_show) && (update->status.phase == IDLE || timeout == 0)) {
            result = 0;
            break;
        }
        if (ush_layer_sync_done(pill->layer)) {
            result = 1;
            break;
        }
        enum wake wake = wait_for_events(pill, fds, timeout);
        if (wake == STOP) {
            result = 2;
            break;
        }
        if (wake == WAYLAND_ERROR) {
            break;
        }
        if (wake == STATUS) {
            int changed = receive(fds[CHANNEL].fd, update, theme, 1);
            if (changed < 0) {
                break;
            }
            if ((changed & STATUS_CHANGED) && update->status.phase != IDLE) {
                saw_show = true;
            }
        }
    }
    ush_layer_cancel_sync(pill->layer);
    return result;
}

static enum session_exit run(struct pill *pill, struct pollfd *fds, struct update *update, struct theme *theme) {
    for (;;) {
        if (ush_layer_dispatch(pill->layer) != USH_OK) {
            return SESSION_FAILED;
        }
        if (ush_layer_surface_is_closed(pill->surface)) {
            return SESSION_HIDE;
        }
        double now = seconds();
        if (update->hide_at && now >= update->hide_at) {
            update->hide_at = 0;
            motion_visible(&pill->motion, false, now);
            ush_layer_surface_mark_dirty(pill->surface);
        }
        double hide_deadline = motion_hide_deadline(&pill->motion);
        if (hide_deadline && (pill->theme.reduced_motion || now >= hide_deadline || !pill->target)) {
            return SESSION_HIDE;
        }
        if (!repaint(pill, &update->status, now)) {
            return pill->target && umber_vulkan_surface_lost(pill->target) ? SESSION_SURFACE_LOST : SESSION_FAILED;
        }

        int timeout = deadline_timeout(hide_deadline ? hide_deadline : update->hide_at);
        if (ush_layer_surface_is_configured(pill->surface) && ush_layer_surface_is_dirty(pill->surface) &&
            !ush_layer_surface_frame_pending(pill->surface) && (timeout < 0 || timeout > PRESENT_RETRY_MS)) {
            timeout = PRESENT_RETRY_MS;
        }
        enum wake wake = wait_for_events(pill, fds, timeout);
        if (wake == STOP) {
            return SESSION_STOP;
        }
        if (wake == CLOSED) {
            return SESSION_HIDE;
        }
        if (wake == WAYLAND_ERROR) {
            return SESSION_FAILED;
        }
        if (wake == STATUS) {
            int changed = receive(fds[CHANNEL].fd, update, theme, 64);
            if (changed < 0) {
                return SESSION_STOP;
            }
            if (changed & THEME_CHANGED) {
                if (pill->theme.bottom_margin != theme->bottom_margin) {
                    ush_layer_margins margins = {.bottom = theme->bottom_margin};
                    (void)ush_layer_surface_set_margin(pill->surface, margins);
                }
                pill->theme = *theme;
                ush_layer_surface_mark_dirty(pill->surface);
            }
            if (changed & STATUS_CHANGED) {
                enum phase phase = update->status.phase;
                now = seconds();
                if (!ush_layer_surface_frame_pending(pill->surface) && !ush_layer_surface_is_dirty(pill->surface)) {
                    pill->motion.last_frame = now;
                }
                motion_phase(&pill->motion, phase, now);
                motion_visible(&pill->motion, phase != IDLE, now);
                ush_layer_surface_mark_dirty(pill->surface);
            }
        }
    }
}

static void cleanup_pill(struct pill *pill) {
    hide(pill);
    umber_close(pill->graphics);
    umber_backend_close(pill->backend);
    ush_layer_close(pill->layer);
    pill->layer = NULL;
}

int render(int channel, int parent, struct update update, struct theme *theme, const umber_face *faces, int face_count) {
    struct pill pill = {0};
    if (ush_layer_open(NULL, &pill.layer) != USH_OK) {
        return RENDER_FAILED;
    }
    struct pollfd fds[WATCH_COUNT] = {
        [DISPLAY] = {.fd = ush_layer_display_fd(pill.layer), .events = POLLIN},
        [CHANNEL] = {.fd = channel, .events = POLLIN},
        [OWNER] = {.fd = parent, .events = POLLIN},
    };
    int result = RENDER_FAILED;
    int synced = sync_registry(&pill, fds, &update, theme, false);
    pill.theme = *theme;
    if (synced == 0 || synced == 2) {
        result = RENDER_OK;
    } else if (synced > 0 && ush_layer_has_shell(pill.layer) && show(&pill) &&
               open_graphics(&pill, faces, face_count)) {
        motion_show(&pill.motion, update.status.phase, seconds());
        enum session_exit exit_kind = run(&pill, fds, &update, theme);
        result = exit_kind == SESSION_FAILED ? RENDER_FAILED : RENDER_OK;
    }
    cleanup_pill(&pill);
    return result;
}

int render_resident(int channel, int parent, const struct update *initial, struct theme *theme,
                    const umber_face *faces, int face_count) {
    struct pill pill = {0};
    if (ush_layer_open(NULL, &pill.layer) != USH_OK) {
        return RENDER_FAILED;
    }
    struct pollfd fds[WATCH_COUNT] = {
        [DISPLAY] = {.fd = ush_layer_display_fd(pill.layer), .events = POLLIN},
        [CHANNEL] = {.fd = channel, .events = POLLIN},
        [OWNER] = {.fd = parent, .events = POLLIN},
    };
    struct update update = initial ? *initial : (struct update){0};
    int result = RENDER_FAILED;
    int synced = sync_registry(&pill, fds, &update, theme, true);
    if (synced == 2) {
        cleanup_pill(&pill);
        return RENDER_OK;
    }
    if (synced == 0) {
        cleanup_pill(&pill);
        return RENDER_WAIT_SHOW;
    }
    if (synced < 0 || !ush_layer_has_shell(pill.layer) || !open_graphics(&pill, faces, face_count)) {
        cleanup_pill(&pill);
        return RENDER_FAILED;
    }
    warmup_graphics(&pill);
    pill.theme = *theme;
    for (;;) {
        bool running = true;
        while (update.status.phase == IDLE) {
            if (ush_layer_dispatch(pill.layer) != USH_OK) {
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
                if (changed & THEME_CHANGED) {
                    pill.theme = *theme;
                }
            }
        }
        if (!running) {
            break;
        }
        pill.theme = *theme;
        if (!show(&pill)) {
            result = RENDER_FAILED;
            break;
        }
        motion_show(&pill.motion, update.status.phase, seconds());
        enum session_exit exit_kind = run(&pill, fds, &update, theme);
        hide(&pill);
        if (exit_kind == SESSION_STOP) {
            result = RENDER_OK;
            break;
        }
        if (exit_kind == SESSION_FAILED) {
            result = RENDER_FAILED;
            break;
        }
        if (exit_kind == SESSION_SURFACE_LOST && umber_backend_lost(pill.backend)) {
            result = RENDER_FAILED;
            break;
        }
        update = (struct update){0};
    }
    cleanup_pill(&pill);
    return result;
}
