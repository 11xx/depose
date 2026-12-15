#ifdef __clang__
#pragma STDC FP_CONTRACT OFF
#endif
#define _POSIX_C_SOURCE 200809L
#include "customize.h"
#include "draw.h"
#include "picker.h"
#include "studio_presets.h"

#include <math.h>
#include <stdalign.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <gishur.h>
#include <json-c/json.h>
#include <linux/input-event-codes.h>
#include <umber_vulkan.h>

enum {
    STUDIO_WIDTH = 760,
    STUDIO_HEIGHT = 600,
    LAYOUT_MAX_NODES = 160,
    LAYOUT_MAX_ATTACH = 8,
    LAYOUT_MAX_DEPTH = 16,
    LAYOUT_MAX_EVALS = 4096,
    LAYOUT_MAX_TEXT_CALLS = 256,
    LAYOUT_MAX_CACHE = 128,
    LAYOUT_MEM_BYTES = 163840,
};

enum control {
    NO_CONTROL, SYSTEM, DARK, LIGHT, EDIT_DARK, EDIT_LIGHT, BACKDROP_DARK, BACKDROP_LIGHT,
    PHASE_FIRST, PHASE_LAST = PHASE_FIRST + 4,
    PRESET_FIRST, PRESET_LAST = PRESET_FIRST + 5,
    SLOT_FIRST, SLOT_LAST = SLOT_FIRST + 7,
    ACCENT_RIM, ACCENT_GLYPH,
    BLUR, OPACITY, MARGIN, SHEEN, REDUCED,
    PICK_SV, PICK_HUE, PICK_ALPHA, OVERLAY, LIVE_TRANSCRIPT, LIVE_LINES_2, LIVE_LINES_3,
    RESET, CANCEL, SAVE, CONTROL_COUNT
};

enum layout_id {
    LY_BTN_TEXT_BASE = 64,
    LY_BTN_SWATCH_BASE = 128,
    LY_TITLE_TEXT = 200,
    LY_APPEARANCE_LABEL,
    LY_PALETTE_MODE_LABEL,
    LY_PREVIEW_STAGE,
    LY_BACKDROP_ROW,
    LY_PRESETS_LABEL,
    LY_PALETTE_LABEL,
    LY_SLIDER_TITLE_BASE = 220,
    LY_SLIDER_VALUE_BASE = 230,
    LY_EDITOR_DIVIDER = 240,
    LY_SLOT_TITLE,
    LY_PICKER_HOST,
    LY_FOOTER_DIVIDER,
    LY_ANON_BASE = 1000,
};

enum text_style {
    STYLE_12 = 0,
    STYLE_13,
    STYLE_14,
    STYLE_22,
};

static const float style_sizes[] = {
    [STYLE_12] = 12.0f,
    [STYLE_13] = 13.0f,
    [STYLE_14] = 14.0f,
    [STYLE_22] = 22.0f,
};

struct control_box {
    float x, y, w, h;
};

struct depose_text_host {
    umber *graphics;
    float scale;
};

struct layout_builder {
    gishur_ctx *ctx;
    uint64_t anon_id;
    gishur_status status;
};

struct depose_snap_ctx {
    float origin_x;
    float origin_y;
};

struct studio {
    struct json_object *config;
    struct theme presets[6][2];
    struct theme theme;
    int portal_scheme;
    bool light, backdrop, accent_glyph, running;
    enum control focus, hover, pressed, sliding;
    int slot, preset;
    float scale_x, scale_y, origin_x, origin_y;
    struct status status;
    struct motion motion;
    struct drawing drawing;
    struct umber_picker picker;
    struct control_box controls[CONTROL_COUNT];
    umber_command commands[256];
    int32_t clips[8];
    uint32_t clip_count;
    uint32_t count;
    char slider_text[4][16];
    _Alignas(max_align_t) unsigned char layout_mem[LAYOUT_MEM_BYTES];
    gishur_ctx *layout;
};

struct chrome {
    uint32_t background, ink, quiet, border, button, hover, hover_border, selected, focus, tint, tint_hover;
};

static const char *const scheme_ids[] = {"dark", "light"};
static const char *const appearance_names[] = {"System", "Dark", "Light"};
static const char *const appearance_ids[] = {"system", "dark", "light"};
static const char *const preset_ids[] = {"default", "frost", "amber", "emerald", "rose", "high-contrast"};
static const char *const preset_names[] = {"Default", "Frost", "Amber", "Emerald", "Rose", "High Contrast"};
static const char *const phase_ids[] = {"starting", "recording", "processing", "delivered", "failed"};
static const char *const phase_names[] = {"Starting", "Recording", "Processing", "Delivered", "Failed"};
static const char *const phase_captions[] = {
    "",
    "Live captions wrap cleanly above the meter as you speak so the newest words stay easy to read while earlier lines gently roll out of view across two or three compact lines.",
    "Preparing transcript",
    "Transcript delivered",
    "Delivery failed",
};
static const char *const slot_names[] = {"Surface", "Caption", "Text", "Glyph", "Rim", "Processing",
                                         "Delivered", "Failed"};
static const char *const color_ids[] = {"surface", "caption_surface", "text", "glyph", "rim_idle",
                                        "rim_processing", "rim_delivered", "rim_failed"};
static const char *const alpha_ids[] = {"surface_alpha", "caption_alpha"};
static const char *const desktop_labels[] = {
    "Editing palette · system default",
    "Editing palette · system dark",
    "Editing palette · system light",
};

static struct json_object *member(struct json_object *object, const char *name) {
    struct json_object *value = NULL;
    json_object_object_get_ex(object, name, &value);
    return value;
}

static const char *string(struct json_object *object, const char *name, const char *fallback) {
    struct json_object *value = member(object, name);
    return json_object_is_type(value, json_type_string) ? json_object_get_string(value) : fallback;
}

static int choice(const char *value, const char *const *names, int count) {
    for (int i = 0; i < count; i++) {
        if (strcmp(value, names[i]) == 0) {
            return i;
        }
    }
    return 0;
}

static struct theme resolve(const struct studio *s, bool light) {
    struct theme theme = s->presets[s->preset][light];
    theme_from_json(&theme, s->config);
    struct json_object *overrides = member(s->config, scheme_ids[light]);
    if (overrides) {
        theme_from_json(&theme, overrides);
    }
    return theme;
}

static void slot_colors(const struct theme *t, uint32_t colors[8], bool accent_glyph) {
    const uint32_t values[] = {t->surface, t->caption_surface, t->text, t->glyph, t->rim_idle,
                               t->rim_processing, accent_glyph ? t->delivered_glyph : t->rim_delivered,
                               accent_glyph ? t->failed_glyph : t->rim_failed};
    memcpy(colors, values, sizeof(values));
}

static void select_color(struct studio *s) {
    uint32_t colors[8];
    slot_colors(&s->theme, colors, s->accent_glyph);
    umber_rgb_to_hsv(colors[s->slot], &s->picker.hue, &s->picker.saturation, &s->picker.value);
    s->picker.alpha = s->slot == 0 ? s->theme.surface_alpha :
                      s->slot == 1 ? s->theme.caption_alpha : 1.0f;
}

static void refresh_theme(struct studio *s) {
    s->theme = resolve(s, s->light);
    select_color(s);
}

static void set_config(struct json_object *object, const char *key, const char *value) {
    json_object_object_add(object, key, json_object_new_string(value));
}

static struct json_object *overrides(struct studio *s) {
    const char *key = scheme_ids[s->light];
    struct json_object *settings = member(s->config, key);
    if (!settings) {
        settings = json_object_new_object();
        json_object_object_add(s->config, key, settings);
    }
    return settings;
}

static void update_picker(struct studio *s, enum umber_picker_drag channel) {
    const char *key = color_ids[s->slot];
    if (s->accent_glyph && s->slot >= 6) {
        key = s->slot == 6 ? "delivered_glyph" : "failed_glyph";
    }
    if (channel == PICKER_ALPHA) {
        if (s->slot >= 2) {
            return;
        }
        s->picker.alpha = fmaxf(0.2f, s->picker.alpha);
        double alpha = round((double)s->picker.alpha * 100.0) / 100.0;
        json_object_object_add(overrides(s), alpha_ids[s->slot], json_object_new_double(alpha));
    } else {
        char hex[8];
        theme_hex(umber_hsv_to_rgb(s->picker.hue, s->picker.saturation, s->picker.value), hex);
        set_config(overrides(s), key, hex);
    }
    s->theme = resolve(s, s->light);
}

struct studio_window_spec studio_spec(const struct studio *studio) {
    (void)studio;
    return (struct studio_window_spec){
        .app_id = "depose-indicator-customize",
        .title = "Dictation indicator",
        .label = "Indicator customizer",
        .width = STUDIO_WIDTH,
        .height = STUDIO_HEIGHT,
        .min_width = 640,
        .min_height = 505,
    };
}

double studio_now(void) {
    struct timespec time;
    clock_gettime(CLOCK_MONOTONIC, &time);
    return (double)time.tv_sec + (double)time.tv_nsec / 1e9;
}

static void choose_phase(struct studio *s, enum phase phase, double now) {
    s->status.phase = phase;
    const char *caption = phase == RECORDING && !s->theme.live_transcript ? "" : phase_captions[phase - STARTING];
    memcpy(s->status.caption, caption, strlen(caption) + 1);
    motion_phase(&s->motion, phase, now);
}

static void emit(struct studio *s, bool save) {
    struct json_object *message = json_object_new_object();
    set_config(message, "action", save ? "save" : "preview");
    if (save) {
        json_object_object_add(message, "config", json_object_get(s->config));
    } else {
        int phase = (int)(s->status.phase - STARTING);
        set_config(message, "phase", phase_ids[phase]);
        set_config(message, "text", s->status.caption);
        json_object_object_add(message, "theme", theme_to_json(&s->theme));
    }
    puts(json_object_to_json_string_ext(message, JSON_C_TO_STRING_PLAIN));
    fflush(stdout);
    json_object_put(message);
}

static void activate(struct studio *s, enum control id) {
    if (id >= SYSTEM && id <= LIGHT) {
        set_config(s->config, "appearance", appearance_ids[id - SYSTEM]);
        s->light = id == LIGHT || (id == SYSTEM && s->portal_scheme == 2);
    } else if (id == EDIT_DARK || id == EDIT_LIGHT) {
        s->light = id == EDIT_LIGHT;
    } else if (id == BACKDROP_DARK || id == BACKDROP_LIGHT) {
        s->backdrop = id == BACKDROP_LIGHT;
    } else if (id >= PHASE_FIRST && id <= PHASE_LAST) {
        choose_phase(s, (enum phase)(STARTING + (id - PHASE_FIRST)), studio_now());
    } else if (id >= PRESET_FIRST && id <= PRESET_LAST) {
        s->preset = (int)(id - PRESET_FIRST);
        set_config(s->config, "preset", preset_ids[s->preset]);
    } else if (id >= SLOT_FIRST && id <= SLOT_LAST) {
        s->slot = (int)(id - SLOT_FIRST);
        s->accent_glyph = false;
    } else if (id == ACCENT_RIM || id == ACCENT_GLYPH) {
        s->accent_glyph = id == ACCENT_GLYPH;
    } else if (id == REDUCED) {
        json_object_object_add(s->config, "reduced_motion", json_object_new_boolean(!s->theme.reduced_motion));
    } else if (id == LIVE_TRANSCRIPT) {
        json_object_object_add(s->config, "live_transcript", json_object_new_boolean(!s->theme.live_transcript));
    } else if (id == LIVE_LINES_2 || id == LIVE_LINES_3) {
        json_object_object_add(s->config, "live_transcript_lines",
                               json_object_new_int(id == LIVE_LINES_3 ? 3 : 2));
    } else if (id == RESET) {
        json_object_object_del(s->config, scheme_ids[s->light]);
        const char *const keys[] = {"shadow_blur", "shadow_opacity", "bottom_margin", "reduced_motion",
                                    "live_transcript", "live_transcript_lines"};
        for (size_t i = 0; i < sizeof(keys) / sizeof(keys[0]); i++) {
            json_object_object_del(s->config, keys[i]);
        }
    } else if (id == OVERLAY || id == SAVE) {
        emit(s, id == SAVE);
    }
    if (id == CANCEL || id == SAVE) {
        s->running = false;
    }
    refresh_theme(s);
    if (id == LIVE_TRANSCRIPT || id == LIVE_LINES_2 || id == LIVE_LINES_3 ||
        (id == RESET && s->status.phase == RECORDING)) {
        choose_phase(s, RECORDING, studio_now());
    }
}

static float positive_scale(float value) {
    return isfinite(value) && value > 0.0f ? value : 1.0f;
}

static umber_rect snap_ui_rect(const struct studio *s, float x, float y, float w, float h) {
    float sx = positive_scale(s->scale_x);
    float sy = positive_scale(s->scale_y);
    umber_rect r = umber_snap_rect(x, y, w, h, sx, sy);
    if (r.w > 0.0f && r.h > 0.0f) {
        r.x += s->origin_x;
        r.y += s->origin_y;
    }
    return r;
}

static gishur_rect depose_snap_gishur_rect(void *user_data, gishur_rect logical_rect,
                                           float scale_x, float scale_y) {
    const struct depose_snap_ctx *ctx = user_data;
    umber_rect snapped = umber_snap_rect(logical_rect.x, logical_rect.y,
                                         logical_rect.width, logical_rect.height,
                                         scale_x, scale_y);
    if (snapped.w <= 0.0f || snapped.h <= 0.0f) {
        return (gishur_rect){0.0f, 0.0f, 0.0f, 0.0f};
    }
    float ox = ctx ? ctx->origin_x : 0.0f;
    float oy = ctx ? ctx->origin_y : 0.0f;
    return (gishur_rect){snapped.x + ox, snapped.y + oy, snapped.w, snapped.h};
}

static gishur_hit_config make_hit_config(const struct studio *s, struct depose_snap_ctx *snap_ctx) {
    snap_ctx->origin_x = s->origin_x;
    snap_ctx->origin_y = s->origin_y;
    gishur_hit_config cfg = gishur_hit_config_default();
    cfg.scale_x = positive_scale(s->scale_x);
    cfg.scale_y = positive_scale(s->scale_y);
    cfg.snap = depose_snap_gishur_rect;
    cfg.snap_user_data = snap_ctx;
    return cfg;
}

static void slider_set_t(struct studio *s, enum control id, float t) {
    t = fminf(1.0f, fmaxf(0.0f, t));
    if (id == MARGIN) {
        json_object_object_add(s->config, "bottom_margin", json_object_new_int((int32_t)lroundf(300.0f * t)));
    } else {
        const char *name = id == BLUR ? "shadow_blur" : id == OPACITY ? "shadow_opacity" : "sheen_alpha";
        double value = id == BLUR ? round((double)t * 180.0) / 10.0 :
                       id == OPACITY ? round((double)t * 85.0) / 100.0 : round((double)t * 50.0) / 100.0;
        json_object_object_add(id == SHEEN ? overrides(s) : s->config, name, json_object_new_double(value));
    }
    s->theme = resolve(s, s->light);
}

static void slider_px(struct studio *s, enum control id, float px) {
    struct control_box box = s->controls[id];
    umber_rect track = snap_ui_rect(s, box.x, box.y, box.w, box.h);
    if (track.w <= 0.0f) {
        return;
    }
    slider_set_t(s, id, (px - track.x) / track.w);
}

static bool is_slider(enum control id) {
    return id >= BLUR && id <= SHEEN;
}

static bool is_picker_bar(enum control id) {
    return id == PICK_HUE || id == PICK_ALPHA;
}

static enum control control_from_id(gishur_id id) {
    if (id.value >= (uint64_t)SYSTEM && id.value < (uint64_t)CONTROL_COUNT) {
        return (enum control)id.value;
    }
    return NO_CONTROL;
}

static enum control hit(const struct studio *s, float px, float py) {
    if (!s->layout) {
        return NO_CONTROL;
    }
    struct depose_snap_ctx snap_ctx = {0};
    gishur_hit_config cfg = make_hit_config(s, &snap_ctx);
    gishur_hit_result hits[32];
    uint32_t total = gishur_ctx_hit_test_all(s->layout, px, py, &cfg, hits,
                                             (uint32_t)(sizeof(hits) / sizeof(hits[0])));
    uint32_t count = total < (uint32_t)(sizeof(hits) / sizeof(hits[0]))
                         ? total
                         : (uint32_t)(sizeof(hits) / sizeof(hits[0]));
    for (uint32_t i = 0; i < count; i++) {
        enum control id = control_from_id(hits[i].id);
        if (id != NO_CONTROL) {
            return id;
        }
    }
    static const enum control padded[] = {BLUR, OPACITY, MARGIN, SHEEN, PICK_HUE, PICK_ALPHA};
    for (size_t i = 0; i < sizeof(padded) / sizeof(padded[0]); i++) {
        enum control id = padded[i];
        struct control_box b = s->controls[id];
        if (b.w <= 0.0f || b.h <= 0.0f) {
            continue;
        }
        float pad_x = 7.0f;
        float pad_y = is_picker_bar(id) ? 3.0f : 0.0f;
        umber_rect r = snap_ui_rect(s, b.x - pad_x, b.y - pad_y, b.w + 2.0f * pad_x, b.h + 2.0f * pad_y);
        if (umber_rect_contains_pixel(r, px, py)) {
            return id;
        }
    }
    return NO_CONTROL;
}

static void arrow(struct studio *s, enum control id, uint32_t key);

bool studio_pointer(struct studio *s, float px, float py, int button) {
    if (button < 0) {
        enum control prev = s->hover;
        s->hover = hit(s, px, py);
        if (s->sliding) {
            slider_px(s, s->sliding, px);
            return true;
        }
        if (umber_picker_pointer_move(&s->picker, px, py)) {
            update_picker(s, s->picker.drag);
            return true;
        }
        return s->hover != prev;
    } else if (button == 0) {
        enum control id = hit(s, px, py);
        s->hover = id;
        if (s->pressed && s->pressed == id) {
            activate(s, id);
        }
        s->sliding = s->pressed = NO_CONTROL;
        umber_picker_pointer_up(&s->picker);
    } else {
        enum control id = hit(s, px, py);
        s->hover = id;
        s->focus = id;
        if (umber_picker_pointer_down(&s->picker, px, py)) {
            update_picker(s, s->picker.drag);
        } else if (is_slider(id)) {
            s->sliding = id;
            slider_px(s, id, px);
        } else {
            s->pressed = id;
        }
    }
    return true;
}

bool studio_pointer_leave(struct studio *s) {
    bool changed = s->hover != NO_CONTROL || s->pressed != NO_CONTROL ||
                   s->sliding != NO_CONTROL || s->picker.drag != PICKER_RELEASED;
    s->hover = NO_CONTROL;
    s->pressed = NO_CONTROL;
    s->sliding = NO_CONTROL;
    umber_picker_pointer_up(&s->picker);
    return changed;
}

bool studio_scroll(struct studio *s, float delta) {
    if (delta == 0.0f || s->sliding || s->picker.drag != PICKER_RELEASED) {
        return false;
    }
    if (!is_slider(s->hover) && !is_picker_bar(s->hover)) {
        return false;
    }
    arrow(s, s->hover, delta < 0.0f ? KEY_RIGHT : KEY_LEFT);
    return true;
}

enum studio_cursor studio_cursor(const struct studio *s) {
    if (s->sliding || s->picker.drag == PICKER_HUE || s->picker.drag == PICKER_ALPHA) {
        return STUDIO_CURSOR_GRABBING;
    }
    if (s->picker.drag == PICKER_SV) {
        return STUDIO_CURSOR_CROSSHAIR;
    }
    if (s->pressed) {
        return STUDIO_CURSOR_POINTER;
    }
    if (s->hover == NO_CONTROL) {
        return STUDIO_CURSOR_DEFAULT;
    }
    if (s->hover == PICK_SV) {
        return STUDIO_CURSOR_CROSSHAIR;
    }
    if (is_slider(s->hover) || is_picker_bar(s->hover)) {
        return STUDIO_CURSOR_GRAB;
    }
    return STUDIO_CURSOR_POINTER;
}

static void arrow(struct studio *s, enum control id, uint32_t key) {
    const float direction = key == KEY_LEFT || key == KEY_DOWN ? -1.0f : 1.0f;
    if (id >= BLUR && id <= SHEEN) {
        float step = id == BLUR ? 0.5f / 18.0f : id == OPACITY ? 0.02f / 0.85f :
                     id == MARGIN ? 5.0f / 300.0f : 0.02f / 0.5f;
        float t = id == BLUR ? s->theme.shadow_blur / 18.0f : id == OPACITY ? s->theme.shadow_opacity / 0.85f :
                  id == MARGIN ? (float)s->theme.bottom_margin / 300.0f : s->theme.sheen_alpha / 0.5f;
        slider_set_t(s, id, t + direction * step);
    } else if (id == PICK_HUE) {
        s->picker.hue = fmodf(s->picker.hue + 360.0f + 5.0f * direction, 360.0f);
        update_picker(s, PICKER_HUE);
    } else if (id == PICK_ALPHA) {
        s->picker.alpha = fminf(1.0f, s->picker.alpha + direction * 0.02f);
        update_picker(s, PICKER_ALPHA);
    } else if (id == PICK_SV) {
        float *value = key == KEY_UP || key == KEY_DOWN ? &s->picker.value : &s->picker.saturation;
        *value = fminf(1.0f, fmaxf(0.0f, *value + direction * 0.02f));
        update_picker(s, PICKER_SV);
    }
}

void studio_key(struct studio *s, uint32_t key, bool shift) {
    if (key == KEY_ESC) {
        s->running = false;
    } else if (key == KEY_TAB) {
        int id = (int)s->focus;
        int step = shift ? -1 : 1;
        do {
            id = (id + step + (int)CONTROL_COUNT) % (int)CONTROL_COUNT;
        } while (id != (int)s->focus && s->controls[id].w <= 0.0f);
        s->focus = (enum control)id;
    } else if (key == KEY_ENTER || key == KEY_SPACE) {
        if (s->focus && s->controls[s->focus].w > 0.0f) {
            activate(s, s->focus);
        }
    } else if (key == KEY_LEFT || key == KEY_RIGHT || key == KEY_UP || key == KEY_DOWN) {
        arrow(s, s->focus, key);
    }
}

bool studio_running(const struct studio *s) {
    return s->running;
}

bool studio_animate(const struct studio *s, double now) {
    return motion_animated(&s->motion, &s->status, now, &s->theme) ||
           (!s->theme.reduced_motion && s->status.phase == RECORDING);
}

#define RGB(hex) (((hex) & 255U) << 16 | ((hex) & 0xff00U) | ((hex) >> 16))
#define OPAQUE(hex) (0xff000000U | RGB(hex))

static struct chrome chrome(bool light) {
    return light ? (struct chrome){OPAQUE(0xf4f5f8U), OPAQUE(0x172032U), OPAQUE(0x4c5970U), OPAQUE(0xc8d0deU),
                                   OPAQUE(0xe9edf4U), OPAQUE(0xdfe6f2U), OPAQUE(0x98a8c2U), OPAQUE(0xd5e3f6U),
                                   OPAQUE(0x285793U), OPAQUE(0x244e88U), OPAQUE(0x1d4072U)} :
                   (struct chrome){OPAQUE(0x151a24U), OPAQUE(0xebf0fbU), OPAQUE(0xb0bdd3U), OPAQUE(0x414b61U),
                                   OPAQUE(0x222a3aU), OPAQUE(0x2a3448U), OPAQUE(0x5c6a86U), OPAQUE(0x303f57U),
                                   OPAQUE(0x9bbff6U), OPAQUE(0xa2c9ffU), OPAQUE(0xb8d6ffU)};
}

static uint64_t text_rev(const char *text, uint32_t len) {
    uint64_t hash = UINT64_C(14695981039346656037);
    for (uint32_t i = 0; i < len; i++) {
        hash ^= (unsigned char)text[i];
        hash *= UINT64_C(1099511628211);
    }
    return hash ? hash : 1U;
}

static gishur_rev scale_env_rev(const umber *graphics, float scale) {
    uint32_t bits = 0U;
    memcpy(&bits, &scale, sizeof(bits));
    return gishur_rev_make(((uint64_t)(graphics != NULL) << 32) | (uint64_t)bits | (UINT64_C(1) << 40));
}

static gishur_status depose_measure_text(void *user_data, gishur_id node_id, const gishur_text_spec *text,
                                         const gishur_text_constraint *constraint,
                                         gishur_paragraph_result *out_result) {
    (void)node_id;
    (void)constraint;
    const struct depose_text_host *host = user_data;
    if (!text || !out_result) {
        return GISHUR_ERR_TEXT_MEASURE;
    }
    float size = text->style_id < (sizeof(style_sizes) / sizeof(style_sizes[0])) ? style_sizes[text->style_id] : 13.0f;
    *out_result = (gishur_paragraph_result){0};
    out_result->line_count = 1U;
    if (!host || !host->graphics || host->scale <= 0.0f) {
        out_result->width = (float)text->len * size * 0.55f;
        out_result->height = size * 1.45f;
        out_result->first_baseline = size * 1.10f;
        out_result->last_baseline = out_result->first_baseline;
        out_result->min_content_width = out_result->width;
        out_result->max_content_width = out_result->width;
        return GISHUR_OK;
    }
    umber_extent ext = umber_measure(host->graphics, text->utf8, text->len, size * host->scale, 400, 0, 0.0f, NULL, 0);
    float measured_h = ext.line > 0.0f ? ext.line / host->scale : size * 1.45f;
    out_result->width = ext.width / host->scale;
    out_result->height = fmaxf(measured_h, size * 1.45f);
    out_result->first_baseline = measured_h * 0.78f;
    out_result->last_baseline = out_result->first_baseline;
    out_result->min_content_width = out_result->width;
    out_result->max_content_width = out_result->width;
    return GISHUR_OK;
}

static bool ensure_layout(struct studio *s) {
    if (s->layout) {
        return true;
    }
    gishur_limits limits = {
        .max_nodes = LAYOUT_MAX_NODES,
        .max_attachments = LAYOUT_MAX_ATTACH,
        .max_depth = LAYOUT_MAX_DEPTH,
        .max_evals = LAYOUT_MAX_EVALS,
        .max_text_calls = LAYOUT_MAX_TEXT_CALLS,
        .max_cache_entries = LAYOUT_MAX_CACHE,
    };
    gishur_mem_desc mem = {
        .data = s->layout_mem,
        .size = sizeof(s->layout_mem),
        .alignment = _Alignof(max_align_t),
        .kind = GISHUR_STORAGE_RAW_BYTES,
    };
    return gishur_init(mem, &limits, &s->layout) == GISHUR_OK;
}

static gishur_node_idx push_node(struct layout_builder *b, const gishur_decl *decl) {
    if (b->status != GISHUR_OK) {
        return gishur_node_idx_invalid();
    }
    gishur_node_idx idx = gishur_node_idx_invalid();
    b->status = gishur_node_push(b->ctx, decl, &idx);
    return idx;
}

static gishur_id next_anon_id(struct layout_builder *b) {
    return gishur_id_make(LY_ANON_BASE + b->anon_id++);
}

static gishur_node_idx push_box(struct layout_builder *b, gishur_id id, gishur_node_idx parent,
                                gishur_axis axis, gishur_axis_sizing w, gishur_axis_sizing h,
                                gishur_edges pad, float gap) {
    gishur_decl d = gishur_decl_default(id, parent);
    d.axis = axis;
    d.width = w;
    d.height = h;
    d.padding = pad;
    d.gap = gap;
    return push_node(b, &d);
}

static gishur_node_idx push_spacer(struct layout_builder *b, gishur_node_idx parent,
                                   gishur_axis_sizing w, gishur_axis_sizing h) {
    return push_box(b, next_anon_id(b), parent, GISHUR_AXIS_HORIZONTAL, w, h, gishur_edges_all(0.0f), 0.0f);
}

static void push_text(struct layout_builder *b, gishur_id id, gishur_node_idx parent,
                      const char *text, enum text_style style, gishur_axis_sizing w, gishur_axis_sizing h) {
    uint32_t len = (uint32_t)strlen(text);
    gishur_decl d = gishur_decl_default(id, parent);
    d.rev = gishur_rev_make(text_rev(text, len));
    d.width = w;
    d.height = h;
    d.flags = GISHUR_DECL_HAS_TEXT;
    d.text.utf8 = text;
    d.text.len = len;
    d.text.style_id = (uint32_t)style;
    (void)push_node(b, &d);
}

static void push_button_node(struct layout_builder *b, gishur_node_idx parent, enum control id,
                             const char *text, gishur_axis_sizing w, float h, bool has_swatch) {
    gishur_decl btn = gishur_decl_default(gishur_id_make((uint64_t)id), parent);
    btn.axis = GISHUR_AXIS_HORIZONTAL;
    btn.width = w;
    btn.height = gishur_size_fixed(h);
    btn.cross_align = GISHUR_ALIGN_CENTER;
    if (has_swatch) {
        btn.padding = gishur_edges_make(7.0f, 3.0f, 0.0f, 0.0f);
        btn.gap = 6.0f;
        gishur_node_idx bi = push_node(b, &btn);
        (void)push_box(b, gishur_id_make((uint64_t)(LY_BTN_SWATCH_BASE + (int)id)), bi,
                       GISHUR_AXIS_HORIZONTAL, gishur_size_fixed(12.0f), gishur_size_fixed(12.0f),
                       gishur_edges_all(0.0f), 0.0f);
        push_text(b, gishur_id_make((uint64_t)(LY_BTN_TEXT_BASE + (int)id)), bi, text, STYLE_13,
                  gishur_size_grow(0.0f, 0.0f), gishur_size_fit(0.0f, 0.0f));
    } else {
        btn.main_align = GISHUR_ALIGN_CENTER;
        btn.padding = gishur_edges_xy(4.0f, 0.0f);
        gishur_node_idx bi = push_node(b, &btn);
        push_text(b, gishur_id_make((uint64_t)(LY_BTN_TEXT_BASE + (int)id)), bi, text, STYLE_13,
                  gishur_size_fit(0.0f, 0.0f), gishur_size_fit(0.0f, 0.0f));
    }
}

static void format_sliders(struct studio *s) {
    snprintf(s->slider_text[0], sizeof(s->slider_text[0]), "%.1f px", (double)s->theme.shadow_blur);
    snprintf(s->slider_text[1], sizeof(s->slider_text[1]), "%d%%", (int)lroundf(100.0f * s->theme.shadow_opacity));
    snprintf(s->slider_text[2], sizeof(s->slider_text[2]), "%d px", s->theme.bottom_margin);
    snprintf(s->slider_text[3], sizeof(s->slider_text[3]), "%d%%", (int)lroundf(100.0f * s->theme.sheen_alpha));
}

static void build_header_layout(struct layout_builder *b, gishur_node_idx root, const struct studio *s) {
    gishur_node_idx hdr = push_box(b, next_anon_id(b), root, GISHUR_AXIS_HORIZONTAL,
                                   gishur_size_grow(0.0f, 0.0f), gishur_size_fixed(50.0f),
                                   gishur_edges_all(0.0f), 0.0f);
    gishur_node_idx title_box = push_box(b, next_anon_id(b), hdr, GISHUR_AXIS_VERTICAL,
                                         gishur_size_fixed(226.0f), gishur_size_fixed(50.0f),
                                         gishur_edges_make(0.0f, 0.0f, 11.0f, 0.0f), 0.0f);
    push_text(b, gishur_id_make(LY_TITLE_TEXT), title_box, "Dictation indicator", STYLE_22,
              gishur_size_fit(0.0f, 0.0f), gishur_size_fit(0.0f, 0.0f));

    gishur_node_idx app_col = push_box(b, next_anon_id(b), hdr, GISHUR_AXIS_VERTICAL,
                                       gishur_size_fixed(205.0f), gishur_size_fixed(50.0f),
                                       gishur_edges_all(0.0f), 0.0f);
    push_text(b, gishur_id_make(LY_APPEARANCE_LABEL), app_col, "Appearance", STYLE_12,
              gishur_size_fit(0.0f, 0.0f), gishur_size_fixed(20.0f));
    gishur_node_idx app_row = push_box(b, next_anon_id(b), app_col, GISHUR_AXIS_HORIZONTAL,
                                       gishur_size_grow(0.0f, 0.0f), gishur_size_fixed(30.0f),
                                       gishur_edges_all(0.0f), 5.0f);
    for (int i = 0; i < 3; i++) {
        push_button_node(b, app_row, (enum control)(SYSTEM + i), appearance_names[i],
                         gishur_size_fixed(65.0f), 30.0f, false);
    }

    (void)push_spacer(b, hdr, gishur_size_grow(0.0f, 0.0f), gishur_size_fixed(1.0f));

    gishur_node_idx pal_col = push_box(b, next_anon_id(b), hdr, GISHUR_AXIS_VERTICAL,
                                       gishur_size_fixed(244.0f), gishur_size_fixed(50.0f),
                                       gishur_edges_all(0.0f), 0.0f);
    push_text(b, gishur_id_make(LY_PALETTE_MODE_LABEL), pal_col, desktop_labels[s->portal_scheme], STYLE_12,
              gishur_size_fit(0.0f, 0.0f), gishur_size_fixed(20.0f));
    gishur_node_idx pal_row = push_box(b, next_anon_id(b), pal_col, GISHUR_AXIS_HORIZONTAL,
                                       gishur_size_grow(0.0f, 0.0f), gishur_size_fixed(30.0f),
                                       gishur_edges_all(0.0f), 6.0f);
    push_button_node(b, pal_row, EDIT_DARK, "Dark Palette", gishur_size_fixed(116.0f), 30.0f, false);
    push_button_node(b, pal_row, EDIT_LIGHT, "Light Palette", gishur_size_fixed(122.0f), 30.0f, false);
}

static void build_preview_layout(struct layout_builder *b, gishur_node_idx root) {
    gishur_node_idx stage = push_box(b, gishur_id_make(LY_PREVIEW_STAGE), root, GISHUR_AXIS_HORIZONTAL,
                                     gishur_size_grow(0.0f, 0.0f), gishur_size_fixed(153.0f),
                                     gishur_edges_all(0.0f), 0.0f);
    gishur_attach pop = {
        .kind = GISHUR_ATTACH_POPOVER,
        .flags = 0U,
        .topology = gishur_topology_empty(),
        .data.popover = {
            .offset_x = -12.0f,
            .offset_y = 12.0f,
            .element_point = GISHUR_ANCHOR_RIGHT_TOP,
            .target_point = GISHUR_ANCHOR_RIGHT_TOP,
        },
    };
    pop.topology.anchor_target = stage;
    gishur_attach_idx ai = gishur_attach_idx_invalid();
    if (b->status == GISHUR_OK) {
        b->status = gishur_attach_push(b->ctx, &pop, &ai);
    }
    gishur_decl overlay = gishur_decl_default(gishur_id_make(LY_BACKDROP_ROW), stage);
    overlay.algo = GISHUR_ALGO_POPOVER;
    overlay.axis = GISHUR_AXIS_HORIZONTAL;
    overlay.gap = 6.0f;
    overlay.attach = ai;
    gishur_node_idx oi = push_node(b, &overlay);
    push_button_node(b, oi, BACKDROP_DARK, "Dark", gishur_size_fixed(54.0f), 25.0f, false);
    push_button_node(b, oi, BACKDROP_LIGHT, "Light", gishur_size_fixed(64.0f), 25.0f, false);
}

static void build_editor_left_layout(struct layout_builder *b, gishur_node_idx editor_row, const struct studio *s) {
    static const float preset_widths[6] = {67.0f, 58.0f, 67.0f, 80.0f, 57.0f, 111.0f};
    static const char *const slider_titles[3] = {"Shadow blur", "Shadow opacity", "Bottom margin"};

    gishur_node_idx left = push_box(b, next_anon_id(b), editor_row, GISHUR_AXIS_VERTICAL,
                                    gishur_size_fixed(460.0f), gishur_size_grow(0.0f, 0.0f),
                                    gishur_edges_make(0.0f, 0.0f, 5.0f, 0.0f), 0.0f);
    push_text(b, gishur_id_make(LY_PRESETS_LABEL), left, "Presets", STYLE_14,
              gishur_size_fit(0.0f, 0.0f), gishur_size_fixed(22.0f));
    gishur_node_idx prow = push_box(b, next_anon_id(b), left, GISHUR_AXIS_HORIZONTAL,
                                    gishur_size_grow(0.0f, 0.0f), gishur_size_fixed(26.0f),
                                    gishur_edges_all(0.0f), 4.0f);
    for (int i = 0; i < 6; i++) {
        push_button_node(b, prow, (enum control)(PRESET_FIRST + i), preset_names[i],
                         gishur_size_fixed(preset_widths[i]), 26.0f, false);
    }

    (void)push_spacer(b, left, gishur_size_fixed(1.0f), gishur_size_fixed(11.0f));
    push_text(b, gishur_id_make(LY_PALETTE_LABEL), left, "Palette colors", STYLE_14,
              gishur_size_fit(0.0f, 0.0f), gishur_size_fixed(22.0f));
    gishur_node_idx pgrid = push_box(b, next_anon_id(b), left, GISHUR_AXIS_VERTICAL,
                                     gishur_size_grow(0.0f, 0.0f), gishur_size_fixed(57.0f),
                                     gishur_edges_all(0.0f), 5.0f);
    for (int r = 0; r < 2; r++) {
        gishur_node_idx srow = push_box(b, next_anon_id(b), pgrid, GISHUR_AXIS_HORIZONTAL,
                                        gishur_size_grow(0.0f, 0.0f), gishur_size_fixed(26.0f),
                                        gishur_edges_all(0.0f), 7.0f);
        for (int c = 0; c < 4; c++) {
            int i = r * 4 + c;
            push_button_node(b, srow, (enum control)(SLOT_FIRST + i), slot_names[i],
                             gishur_size_fixed(108.0f), 26.0f, true);
        }
    }

    (void)push_spacer(b, left, gishur_size_fixed(1.0f), gishur_size_fixed(7.0f));
    gishur_node_idx scol = push_box(b, next_anon_id(b), left, GISHUR_AXIS_VERTICAL,
                                    gishur_size_grow(0.0f, 0.0f), gishur_size_fixed(73.0f),
                                    gishur_edges_all(0.0f), 5.0f);
    for (int i = 0; i < 3; i++) {
        gishur_node_idx row = push_box(b, next_anon_id(b), scol, GISHUR_AXIS_HORIZONTAL,
                                       gishur_size_grow(0.0f, 0.0f), gishur_size_fixed(21.0f),
                                       gishur_edges_all(0.0f), 4.0f);
        push_text(b, gishur_id_make((uint64_t)(LY_SLIDER_TITLE_BASE + i)), row, slider_titles[i], STYLE_13,
                  gishur_size_fixed(111.0f), gishur_size_fixed(21.0f));
        (void)push_box(b, gishur_id_make((uint64_t)(BLUR + i)), row, GISHUR_AXIS_HORIZONTAL,
                       gishur_size_fixed(262.0f), gishur_size_fixed(21.0f), gishur_edges_all(0.0f), 0.0f);
        (void)push_spacer(b, row, gishur_size_fixed(7.0f), gishur_size_fixed(1.0f));
        push_text(b, gishur_id_make((uint64_t)(LY_SLIDER_VALUE_BASE + i)), row, s->slider_text[i], STYLE_13,
                  gishur_size_fixed(66.0f), gishur_size_fixed(21.0f));
    }

    (void)push_spacer(b, left, gishur_size_fixed(1.0f), gishur_size_fixed(9.0f));
    gishur_node_idx brow = push_box(b, next_anon_id(b), left, GISHUR_AXIS_HORIZONTAL,
                                    gishur_size_grow(0.0f, 0.0f), gishur_size_fixed(26.0f),
                                    gishur_edges_all(0.0f), 0.0f);
    push_button_node(b, brow, REDUCED, "Reduced motion", gishur_size_fixed(135.0f), 26.0f, false);
    if (s->slot == 0) {
        (void)push_spacer(b, brow, gishur_size_fixed(12.0f), gishur_size_fixed(1.0f));
        gishur_node_idx sl = push_box(b, next_anon_id(b), brow, GISHUR_AXIS_VERTICAL,
                                      gishur_size_fixed(54.0f), gishur_size_fixed(26.0f),
                                      gishur_edges_make(0.0f, 0.0f, 3.0f, 0.0f), 0.0f);
        push_text(b, gishur_id_make(LY_SLIDER_TITLE_BASE + 3), sl, "Sheen", STYLE_13,
                  gishur_size_fit(0.0f, 0.0f), gishur_size_fit(0.0f, 0.0f));
        (void)push_box(b, gishur_id_make(SHEEN), brow, GISHUR_AXIS_HORIZONTAL,
                       gishur_size_fixed(174.0f), gishur_size_fixed(24.0f), gishur_edges_all(0.0f), 0.0f);
        (void)push_spacer(b, brow, gishur_size_fixed(17.0f), gishur_size_fixed(1.0f));
        gishur_node_idx sv = push_box(b, next_anon_id(b), brow, GISHUR_AXIS_VERTICAL,
                                      gishur_size_fixed(66.0f), gishur_size_fixed(26.0f),
                                      gishur_edges_make(0.0f, 0.0f, 3.0f, 0.0f), 0.0f);
        push_text(b, gishur_id_make(LY_SLIDER_VALUE_BASE + 3), sv, s->slider_text[3], STYLE_13,
                  gishur_size_fit(0.0f, 0.0f), gishur_size_fit(0.0f, 0.0f));
    }
}

static void build_editor_right_layout(struct layout_builder *b, gishur_node_idx editor_row, const struct studio *s) {
    gishur_node_idx div_slot = push_box(b, next_anon_id(b), editor_row, GISHUR_AXIS_VERTICAL,
                                        gishur_size_fixed(25.0f), gishur_size_grow(0.0f, 0.0f),
                                        gishur_edges_make(7.0f, 17.0f, 5.0f, 2.0f), 0.0f);
    (void)push_box(b, gishur_id_make(LY_EDITOR_DIVIDER), div_slot, GISHUR_AXIS_VERTICAL,
                   gishur_size_fixed(1.0f), gishur_size_fixed(251.0f), gishur_edges_all(0.0f), 0.0f);

    gishur_node_idx right = push_box(b, next_anon_id(b), editor_row, GISHUR_AXIS_VERTICAL,
                                     gishur_size_fixed(227.0f), gishur_size_grow(0.0f, 0.0f),
                                     gishur_edges_all(0.0f), 6.0f);
    gishur_node_idx rhead = push_box(b, next_anon_id(b), right, GISHUR_AXIS_HORIZONTAL,
                                     gishur_size_grow(0.0f, 0.0f), gishur_size_fixed(25.0f),
                                     gishur_edges_all(0.0f), 0.0f);
    gishur_node_idx st_box = push_box(b, next_anon_id(b), rhead, GISHUR_AXIS_VERTICAL,
                                      gishur_size_fixed(118.0f), gishur_size_fixed(25.0f),
                                      gishur_edges_make(0.0f, 0.0f, 5.0f, 0.0f), 0.0f);
    push_text(b, gishur_id_make(LY_SLOT_TITLE), st_box, slot_names[s->slot], STYLE_14,
              gishur_size_fit(0.0f, 0.0f), gishur_size_fit(0.0f, 0.0f));
    if (s->slot >= 6) {
        (void)push_spacer(b, rhead, gishur_size_grow(0.0f, 0.0f), gishur_size_fixed(1.0f));
        push_button_node(b, rhead, ACCENT_RIM, "Rim", gishur_size_fixed(43.0f), 25.0f, false);
        (void)push_spacer(b, rhead, gishur_size_fixed(4.0f), gishur_size_fixed(1.0f));
        push_button_node(b, rhead, ACCENT_GLYPH, "Glyph", gishur_size_fixed(59.0f), 25.0f, false);
    }
    bool has_opacity = s->slot < 2;
    float field_h = 224.0f - (has_opacity ? 80.0f : 56.0f);
    gishur_node_idx phost = push_box(b, gishur_id_make(LY_PICKER_HOST), right, GISHUR_AXIS_VERTICAL,
                                     gishur_size_fixed(218.0f), gishur_size_fixed(224.0f),
                                     gishur_edges_all(0.0f), 10.0f);
    (void)push_box(b, gishur_id_make(PICK_SV), phost, GISHUR_AXIS_HORIZONTAL,
                   gishur_size_grow(0.0f, 0.0f), gishur_size_fixed(field_h),
                   gishur_edges_all(0.0f), 0.0f);
    (void)push_box(b, gishur_id_make(PICK_HUE), phost, GISHUR_AXIS_HORIZONTAL,
                   gishur_size_grow(0.0f, 0.0f), gishur_size_fixed(14.0f),
                   gishur_edges_all(0.0f), 0.0f);
    if (has_opacity) {
        (void)push_box(b, gishur_id_make(PICK_ALPHA), phost, GISHUR_AXIS_HORIZONTAL,
                       gishur_size_grow(0.0f, 0.0f), gishur_size_fixed(14.0f),
                       gishur_edges_all(0.0f), 0.0f);
    }
}

static gishur_status solve_studio_layout(struct studio *s, umber *graphics, float scale, gishur_frame *out_frame) {
    if (!ensure_layout(s)) {
        return GISHUR_ERR_NO_CAPACITY;
    }
    struct depose_text_host host = {.graphics = graphics, .scale = scale};
    gishur_solve_config cfg = {
        .viewport_width = (float)STUDIO_WIDTH,
        .viewport_height = (float)STUDIO_HEIGHT,
        .env_rev = scale_env_rev(graphics, scale),
        .mode_flags = GISHUR_MODE_CORE | GISHUR_MODE_POPOVER,
        .text_host = {.measure = depose_measure_text, .user_data = &host},
    };
    gishur_status st = gishur_frame_begin(s->layout, &cfg);
    if (st != GISHUR_OK) {
        return st;
    }

    struct layout_builder b = {.ctx = s->layout, .anon_id = 0U, .status = GISHUR_OK};
    gishur_node_idx root = push_box(&b, next_anon_id(&b), gishur_node_idx_invalid(), GISHUR_AXIS_VERTICAL,
                                    gishur_size_fixed((float)STUDIO_WIDTH), gishur_size_fixed((float)STUDIO_HEIGHT),
                                    gishur_edges_make(24.0f, 24.0f, 13.0f, 10.0f), 0.0f);

    build_header_layout(&b, root, s);
    (void)push_spacer(&b, root, gishur_size_fixed(1.0f), gishur_size_fixed(19.0f));
    build_preview_layout(&b, root);
    (void)push_spacer(&b, root, gishur_size_fixed(1.0f), gishur_size_fixed(10.0f));

    gishur_node_idx phase_row = push_box(&b, next_anon_id(&b), root, GISHUR_AXIS_HORIZONTAL,
                                         gishur_size_grow(0.0f, 0.0f), gishur_size_fixed(30.0f),
                                         gishur_edges_all(0.0f), 8.0f);
    for (int i = 0; i < 5; i++) {
        push_button_node(&b, phase_row, (enum control)(PHASE_FIRST + i), phase_names[i],
                         gishur_size_grow(0.0f, 0.0f), 30.0f, false);
    }

    (void)push_spacer(&b, root, gishur_size_fixed(1.0f), gishur_size_fixed(8.0f));
    gishur_node_idx editor_row = push_box(&b, next_anon_id(&b), root, GISHUR_AXIS_HORIZONTAL,
                                          gishur_size_grow(0.0f, 0.0f), gishur_size_fixed(258.0f),
                                          gishur_edges_all(0.0f), 0.0f);
    build_editor_left_layout(&b, editor_row, s);
    build_editor_right_layout(&b, editor_row, s);

    (void)push_spacer(&b, root, gishur_size_fixed(1.0f), gishur_size_fixed(10.0f));
    (void)push_box(&b, gishur_id_make(LY_FOOTER_DIVIDER), root, GISHUR_AXIS_HORIZONTAL,
                   gishur_size_grow(0.0f, 0.0f), gishur_size_fixed(1.0f), gishur_edges_all(0.0f), 0.0f);
    (void)push_spacer(&b, root, gishur_size_fixed(1.0f), gishur_size_fixed(10.0f));

    gishur_node_idx footer = push_box(&b, next_anon_id(&b), root, GISHUR_AXIS_HORIZONTAL,
                                      gishur_size_grow(0.0f, 0.0f), gishur_size_fixed(28.0f),
                                      gishur_edges_all(0.0f), 0.0f);
    push_button_node(&b, footer, OVERLAY, "Test on Overlay", gishur_size_fixed(136.0f), 28.0f, false);
    (void)push_spacer(&b, footer, gishur_size_fixed(9.0f), gishur_size_fixed(1.0f));
    push_button_node(&b, footer, LIVE_TRANSCRIPT, "Live transcript", gishur_size_fixed(140.0f), 28.0f, false);
    (void)push_spacer(&b, footer, gishur_size_fixed(9.0f), gishur_size_fixed(1.0f));
    push_button_node(&b, footer, LIVE_LINES_2, "2 lines", gishur_size_fixed(64.0f), 28.0f, false);
    (void)push_spacer(&b, footer, gishur_size_fixed(4.0f), gishur_size_fixed(1.0f));
    push_button_node(&b, footer, LIVE_LINES_3, "3 lines", gishur_size_fixed(64.0f), 28.0f, false);
    (void)push_spacer(&b, footer, gishur_size_grow(0.0f, 0.0f), gishur_size_fixed(1.0f));
    gishur_node_idx actions = push_box(&b, next_anon_id(&b), footer, GISHUR_AXIS_HORIZONTAL,
                                       gishur_size_fit(0.0f, 0.0f), gishur_size_fixed(28.0f),
                                       gishur_edges_all(0.0f), 9.0f);
    push_button_node(&b, actions, RESET, "Reset", gishur_size_fixed(82.0f), 28.0f, false);
    push_button_node(&b, actions, CANCEL, "Cancel", gishur_size_fixed(82.0f), 28.0f, false);
    push_button_node(&b, actions, SAVE, "Save", gishur_size_fixed(82.0f), 28.0f, false);

    if (b.status != GISHUR_OK) {
        gishur_frame_abort(s->layout);
        return b.status;
    }
    return gishur_frame_commit(s->layout, out_frame);
}

static bool find_box(const gishur_frame *layout, uint64_t id, struct control_box *out) {
    gishur_box box;
    if (!gishur_frame_find_box(layout, gishur_id_make(id), NULL, &box)) {
        return false;
    }
    *out = (struct control_box){box.x, box.y, box.width, box.height};
    return true;
}

static umber_command *rect(struct studio *s, umber_kind kind, float x, float y, float w, float h,
                           float r, uint32_t color) {
    umber_command *c = &s->commands[s->count++];
    *c = (umber_command){.kind = (uint16_t)kind, .x = x, .y = y, .w = w, .h = h, .colour = color,
                         .radii = {r, r, r, r}};
    return c;
}

static void label(struct studio *s, const char *text, float x, float y, float w, float size, uint32_t color) {
    umber_command *c = rect(s, UMBER_TEXT, x, y, w, size * 1.45f, 0.0f, color);
    c->text = text;
    c->length = (uint32_t)strlen(text);
    c->p[0] = size;
    c->p[1] = 400.0f;
}

static void label_node(struct studio *s, const gishur_frame *layout, uint64_t id,
                       const char *text, float min_w, float size, uint32_t color) {
    gishur_node_idx idx = gishur_node_idx_invalid();
    gishur_box box;
    if (!gishur_frame_find_box(layout, gishur_id_make(id), &idx, &box)) {
        return;
    }
    gishur_paragraph_result para;
    float width = fmaxf(box.width + 2.0f, min_w);
    if (gishur_frame_find_paragraph(layout, idx, &para)) {
        width = fmaxf(width, para.width + 2.0f);
    }
    label(s, text, box.x, box.y, width, size, color);
}

static void outline(struct studio *s, struct control_box b, float radius, uint32_t color) {
    rect(s, UMBER_BORDER, b.x, b.y, b.w, b.h, radius, color)->p[0] = 1.0f;
}

static void button(struct studio *s, const gishur_frame *layout, struct chrome c, enum control id,
                   const char *text, bool active, uint32_t swatch) {
    struct control_box b = s->controls[id];
    if (b.w <= 0.0f) {
        return;
    }
    bool primary = id == SAVE;
    bool hovered = s->hover == id && (!s->pressed || s->pressed == id) && !s->sliding &&
                   s->picker.drag == PICKER_RELEASED;
    bool down = s->pressed == id && s->hover == id;
    uint32_t fill = primary ? (hovered || down ? c.tint_hover : c.tint) :
                    active || down ? c.selected :
                    hovered ? c.hover : c.button;
    uint32_t border = s->focus == id ? c.focus :
                      active || down ? c.tint :
                      hovered ? c.hover_border : c.border;
    rect(s, UMBER_FILL, b.x, b.y, b.w, b.h, 5.0f, fill);
    outline(s, b, 5.0f, border);

    struct control_box sw = {0};
    if (swatch && find_box(layout, (uint64_t)(LY_BTN_SWATCH_BASE + (int)id), &sw)) {
        rect(s, UMBER_FILL, sw.x, sw.y, sw.w, sw.h, 3.0f, swatch);
    }
    struct control_box tb = {0};
    float tx = b.x + (swatch ? 25.0f : 9.0f);
    float ty = b.y + (b.h - 13.0f * 1.45f) * 0.5f;
    float tw = b.w - (swatch ? 28.0f : 12.0f);
    if (find_box(layout, (uint64_t)(LY_BTN_TEXT_BASE + (int)id), &tb)) {
        tx = swatch ? tb.x : fmaxf(b.x + 4.0f, tb.x);
        ty = tb.y;
        tw = swatch ? tb.w : fmaxf(b.x + b.w - 2.0f - tx, tb.w + 2.0f);
    }
    label(s, text, tx, ty, tw, 13.0f,
          primary ? (s->light ? OPAQUE(0xffffffU) : OPAQUE(0x172032U)) : c.ink);
}

static void intersect_clip(int32_t out[4], const int32_t a[4], const int32_t b[4]) {
    int32_t x0 = a[0] > b[0] ? a[0] : b[0];
    int32_t y0 = a[1] > b[1] ? a[1] : b[1];
    int32_t x1 = a[0] + a[2] < b[0] + b[2] ? a[0] + a[2] : b[0] + b[2];
    int32_t y1 = a[1] + a[3] < b[1] + b[3] ? a[1] + a[3] : b[1] + b[3];
    out[0] = x0;
    out[1] = y0;
    out[2] = x1 > x0 ? x1 - x0 : 0;
    out[3] = y1 > y0 ? y1 - y0 : 0;
}

static void pill_preview(struct studio *s, const gishur_frame *layout, umber *g,
                         float display_scale, double now,
                         uint32_t *pill_begin, uint32_t *pill_end) {
    struct control_box stage_box = {0};
    if (!find_box(layout, LY_PREVIEW_STAGE, &stage_box)) {
        return;
    }
    uint32_t from = s->backdrop ? OPAQUE(0xf0f4fbU) : OPAQUE(0x252e41U);
    uint32_t to = s->backdrop ? OPAQUE(0xccdaebU) : OPAQUE(0x111522U);
    umber_command *stage = rect(s, UMBER_GRADIENT, stage_box.x, stage_box.y, stage_box.w, stage_box.h, 9.0f, from);
    stage->colour2 = to;
    stage->p[0] = 30.0f;

    int32_t stage_clip[4] = {0};
    umber_snap_clip(stage_box.x, stage_box.y, stage_box.w, stage_box.h,
                    s->scale_x, s->scale_y, stage_clip);
    if (stage_clip[2] > 0 && stage_clip[3] > 0) {
        stage_clip[0] += (int32_t)lroundf(s->origin_x);
        stage_clip[1] += (int32_t)lroundf(s->origin_y);
    }
    memcpy(&s->clips[0], stage_clip, sizeof(stage_clip));
    s->clip_count = 1;

    umber_rect stage_px = snap_ui_rect(s, stage_box.x, stage_box.y, stage_box.w, stage_box.h);
    float pill_scale = display_scale > 0.0f ? display_scale : 1.0f;
    float pill_x = roundf(stage_px.x + (stage_px.w - (float)WIDTH * pill_scale) * 0.5f);
    float pill_y = roundf(stage_px.y + (stage_px.h - (HEIGHT - 8.f) * pill_scale) * 0.5f);
    // The preview stays at display scale while the window controls shrink.
    struct control_box dark = s->controls[BACKDROP_DARK];
    if (dark.w > 0) {
        umber_rect button_px = snap_ui_rect(s, dark.x, dark.y, dark.w, dark.h);
        float right_limit = button_px.x - 8.f * pill_scale;
        pill_x = fminf(pill_x, floorf(right_limit - (WIDTH - 20.f) * pill_scale));
    }

    if (s->status.phase == RECORDING) {
        double t = s->theme.reduced_motion ? 1.0 : now - s->motion.phase_at;
        for (int i = 0; i < LEVELS; i++) {
            float sample = 0.50f + 0.46f * sinf((float)t * 8.0f - (float)i * 0.61f);
            s->status.levels[i] = sample * sample * (1.0f - 0.045f * (float)abs(i - LEVELS / 2));
        }
    }
    motion_step(&s->motion, &s->status, now, &s->theme);
    umber_frame frame = draw(&s->drawing, g, &s->status, &s->motion, pill_scale, now, &s->theme);
    if (frame.clip_count) {
        int32_t caption_clip[4] = {
            frame.clips[0] + (int32_t)lroundf(pill_x),
            frame.clips[1] + (int32_t)lroundf(pill_y),
            frame.clips[2],
            frame.clips[3],
        };
        intersect_clip(&s->clips[4], &s->clips[0], caption_clip);
        s->clip_count = 2;
    }
    *pill_begin = s->count;
    for (uint32_t i = 0; i < frame.count; i++) {
        umber_command c = frame.commands[i];
        c.x += pill_x;
        c.y += pill_y;
        c.clip = c.clip ? 2 : 1;
        s->commands[s->count++] = c;
    }
    *pill_end = s->count;

    const struct chrome backdrop = chrome(s->backdrop);
    button(s, layout, backdrop, BACKDROP_DARK, "Dark", !s->backdrop, 0);
    button(s, layout, backdrop, BACKDROP_LIGHT, "Light", s->backdrop, 0);
}

static void slider_ui(struct studio *s, const gishur_frame *layout, struct chrome c,
                      enum control id, const char *title, float value, float max) {
    int index = (int)(id - BLUR);
    struct control_box b = s->controls[id];
    if (b.w <= 0.0f) {
        return;
    }
    label_node(s, layout, (uint64_t)(LY_SLIDER_TITLE_BASE + index), title, 111.0f, 13.0f, c.ink);
    label_node(s, layout, (uint64_t)(LY_SLIDER_VALUE_BASE + index), s->slider_text[index], 66.0f, 13.0f, c.quiet);
    float t = fminf(1.0f, value / max);
    bool hot = s->sliding == id || (s->hover == id && !s->sliding && !s->pressed && s->picker.drag == PICKER_RELEASED);
    float thumb = hot ? 12.0f : 10.0f;
    rect(s, UMBER_FILL, b.x, b.y + 8.0f, b.w, 4.0f, 2.0f, c.border);
    rect(s, UMBER_FILL, b.x, b.y + 8.0f, b.w * t, 4.0f, 2.0f, hot ? c.tint_hover : c.tint);
    rect(s, UMBER_FILL, b.x + b.w * t - thumb * 0.5f, b.y + 10.0f - thumb * 0.5f, thumb, thumb, thumb * 0.5f,
         hot ? c.tint_hover : c.tint);
    if (s->focus == id) {
        outline(s, (struct control_box){b.x - 8.0f, b.y - 1.0f, b.w + 16.0f, 22.0f}, 5.0f, c.focus);
    }
}

static void picker_control_focus(struct studio *s, struct chrome c, enum control id) {
    struct control_box box = s->controls[id];
    if (box.w > 0.0f && s->focus == id) {
        outline(s, (struct control_box){box.x - 4.0f, box.y - 4.0f, box.w + 8.0f, box.h + 8.0f}, 3.0f, c.focus);
    }
}

static void editor(struct studio *s, const gishur_frame *layout, struct chrome c) {
    label_node(s, layout, LY_PRESETS_LABEL, "Presets", 100.0f, 14.0f, c.quiet);
    for (int i = 0; i < 6; i++) {
        button(s, layout, c, (enum control)(PRESET_FIRST + i), preset_names[i], s->preset == i, 0);
    }

    label_node(s, layout, LY_PALETTE_LABEL, "Palette colors", 155.0f, 14.0f, c.quiet);
    uint32_t colors[8];
    slot_colors(&s->theme, colors, s->accent_glyph);
    for (int i = 0; i < 8; i++) {
        button(s, layout, c, (enum control)(SLOT_FIRST + i), slot_names[i], s->slot == i, colors[i] | 0xff000000U);
    }

    slider_ui(s, layout, c, BLUR, "Shadow blur", s->theme.shadow_blur, 18.0f);
    slider_ui(s, layout, c, OPACITY, "Shadow opacity", s->theme.shadow_opacity, 0.85f);
    slider_ui(s, layout, c, MARGIN, "Bottom margin", (float)s->theme.bottom_margin, 300.0f);
    button(s, layout, c, REDUCED, "Reduced motion", s->theme.reduced_motion, 0);
    if (s->slot == 0 && s->controls[SHEEN].w > 0.0f) {
        struct control_box b = s->controls[SHEEN];
        label_node(s, layout, LY_SLIDER_TITLE_BASE + 3, "Sheen", 59.0f, 13.0f, c.ink);
        float t = s->theme.sheen_alpha * 2.0f;
        bool hot = s->sliding == SHEEN ||
                   (s->hover == SHEEN && !s->sliding && !s->pressed && s->picker.drag == PICKER_RELEASED);
        float thumb = hot ? 12.0f : 10.0f;
        rect(s, UMBER_FILL, b.x, b.y + 11.0f, b.w, 4.0f, 2.0f, c.border);
        rect(s, UMBER_FILL, b.x, b.y + 11.0f, b.w * t, 4.0f, 2.0f, hot ? c.tint_hover : c.tint);
        rect(s, UMBER_FILL, b.x + b.w * t - thumb * 0.5f, b.y + 13.0f - thumb * 0.5f, thumb, thumb, thumb * 0.5f,
             hot ? c.tint_hover : c.tint);
        label_node(s, layout, LY_SLIDER_VALUE_BASE + 3, s->slider_text[3], 66.0f, 13.0f, c.quiet);
        if (s->focus == SHEEN) {
            outline(s, b, 4.0f, c.focus);
        }
    }

    struct control_box div = {0};
    if (find_box(layout, LY_EDITOR_DIVIDER, &div)) {
        rect(s, UMBER_FILL, div.x, div.y, div.w, div.h, 0.0f, c.border);
    }
    label_node(s, layout, LY_SLOT_TITLE, slot_names[s->slot], 118.0f, 14.0f, c.ink);
    if (s->slot >= 6) {
        button(s, layout, c, ACCENT_RIM, "Rim", !s->accent_glyph, 0);
        button(s, layout, c, ACCENT_GLYPH, "Glyph", s->accent_glyph, 0);
    }

    s->count += umber_picker_draw(&s->picker, s->commands + s->count, c.ink);
    picker_control_focus(s, c, PICK_SV);
    picker_control_focus(s, c, PICK_HUE);
    if (s->picker.opacity) {
        picker_control_focus(s, c, PICK_ALPHA);
    }
}

static void compute_viewport_transform(int pixel_w, int pixel_h, float surface_sx, float surface_sy,
                                       float *ui_sx, float *ui_sy, float *origin_x, float *origin_y) {
    float sx = positive_scale(surface_sx);
    float sy = positive_scale(surface_sy);
    int pw = pixel_w > 0 ? pixel_w : STUDIO_WIDTH;
    int ph = pixel_h > 0 ? pixel_h : STUDIO_HEIGHT;
    double logical_w = (double)pw / (double)sx;
    double logical_h = (double)ph / (double)sy;
    double fit_x = logical_w / (double)STUDIO_WIDTH;
    double fit_y = logical_h / (double)STUDIO_HEIGHT;
    if (fabs(fit_x - 1.0) < 1e-4 && fabs(fit_y - 1.0) < 1e-4) {
        *ui_sx = sx;
        *ui_sy = sy;
        *origin_x = 0.0f;
        *origin_y = 0.0f;
        return;
    }
    double fit = fit_x < fit_y ? fit_x : fit_y;
    *ui_sx = (float)(fit * (double)sx);
    *ui_sy = (float)(fit * (double)sy);
    if (fabs(fit_x - fit_y) <= 1e-4 * fmax(fit_x, fit_y)) {
        *origin_x = 0.0f;
        *origin_y = 0.0f;
        return;
    }
    float logical_ox = (float)((logical_w - (double)STUDIO_WIDTH * fit) * 0.5);
    float logical_oy = (float)((logical_h - (double)STUDIO_HEIGHT * fit) * 0.5);
    *origin_x = umber_snap_edge(logical_ox, sx);
    *origin_y = umber_snap_edge(logical_oy, sy);
}

static void publish_controls(struct studio *s, const gishur_frame *layout) {
    struct control_box next[CONTROL_COUNT] = {0};
    for (enum control id = SYSTEM; id < CONTROL_COUNT; id++) {
        (void)find_box(layout, (uint64_t)id, &next[id]);
    }
    struct control_box host = {0};
    if (find_box(layout, LY_PICKER_HOST, &host)) {
        umber_picker_set_transform(&s->picker, s->scale_x, s->scale_y, s->origin_x, s->origin_y);
        umber_picker_layout(&s->picker, host.x, host.y, host.w, host.h, s->slot < 2);
    }
    memcpy(s->controls, next, sizeof(s->controls));
}

umber_frame studio_frame(struct studio *s, umber *graphics, int pixel_w, int pixel_h,
                         float scale_x, float scale_y, double now) {
    s->count = 0;
    s->clip_count = 0;
    memset(s->clips, 0, sizeof(s->clips));
    float surf_sx = positive_scale(scale_x);
    float surf_sy = positive_scale(scale_y);
    compute_viewport_transform(pixel_w, pixel_h, surf_sx, surf_sy,
                               &s->scale_x, &s->scale_y, &s->origin_x, &s->origin_y);
    float scalar_scale = fminf(s->scale_x, s->scale_y);
    float display_scale = 0.5f * (surf_sx + surf_sy);
    struct chrome c = chrome(s->light);

    format_sliders(s);
    gishur_frame layout = {0};
    if (solve_studio_layout(s, graphics, scalar_scale, &layout) == GISHUR_OK) {
        publish_controls(s, &layout);
    } else if (s->layout) {
        layout = gishur_committed_frame(s->layout);
        umber_picker_set_transform(&s->picker, s->scale_x, s->scale_y, s->origin_x, s->origin_y);
    }
    if (layout.node_count == 0U) {
        return (umber_frame){.clear = c.background};
    }

    int appearance = choice(string(s->config, "appearance", "system"), appearance_ids, 3);
    label_node(s, &layout, LY_TITLE_TEXT, "Dictation indicator", 240.0f, 22.0f, c.ink);
    label_node(s, &layout, LY_APPEARANCE_LABEL, "Appearance", 130.0f, 12.0f, c.quiet);
    label_node(s, &layout, LY_PALETTE_MODE_LABEL, desktop_labels[s->portal_scheme], 244.0f, 12.0f, c.quiet);
    for (int i = 0; i < 3; i++) {
        button(s, &layout, c, (enum control)(SYSTEM + i), appearance_names[i], appearance == i, 0);
    }
    button(s, &layout, c, EDIT_DARK, "Dark Palette", !s->light, 0);
    button(s, &layout, c, EDIT_LIGHT, "Light Palette", s->light, 0);

    uint32_t pill_begin = 0, pill_end = 0;
    pill_preview(s, &layout, graphics, display_scale, now, &pill_begin, &pill_end);
    for (int i = 0; i < 5; i++) {
        button(s, &layout, c, (enum control)(PHASE_FIRST + i), phase_names[i],
               s->status.phase == (enum phase)(STARTING + i), 0);
    }
    editor(s, &layout, c);

    struct control_box fdiv = {0};
    if (find_box(&layout, LY_FOOTER_DIVIDER, &fdiv)) {
        rect(s, UMBER_FILL, fdiv.x, fdiv.y, fdiv.w, fdiv.h, 0.0f, c.border);
    }
    button(s, &layout, c, OVERLAY, "Test on Overlay", false, 0);
    button(s, &layout, c, LIVE_TRANSCRIPT, "Live transcript", s->theme.live_transcript, 0);
    button(s, &layout, c, LIVE_LINES_2, "2 lines", s->theme.live_transcript_lines != 3, 0);
    button(s, &layout, c, LIVE_LINES_3, "3 lines", s->theme.live_transcript_lines == 3, 0);
    button(s, &layout, c, RESET, "Reset", false, 0);
    button(s, &layout, c, CANCEL, "Cancel", false, 0);
    button(s, &layout, c, SAVE, "Save", false, 0);

    for (uint32_t i = 0; i < s->count; i++) {
        if (i >= pill_begin && i < pill_end) {
            continue;
        }
        umber_command *cmd = &s->commands[i];
        if (cmd->kind == UMBER_FILL || cmd->kind == UMBER_BORDER ||
            cmd->kind == UMBER_GRADIENT || cmd->kind == UMBER_SHADOW) {
            umber_rect r = snap_ui_rect(s, cmd->x, cmd->y, cmd->w, cmd->h);
            cmd->x = r.x;
            cmd->y = r.y;
            cmd->w = r.w;
            cmd->h = r.h;
        } else {
            cmd->x = umber_snap_edge(cmd->x, s->scale_x) + s->origin_x;
            cmd->y = umber_snap_edge(cmd->y, s->scale_y) + s->origin_y;
            cmd->w *= s->scale_x;
            cmd->h *= s->scale_y;
        }
        for (int corner = 0; corner < 4; corner++) {
            cmd->radii[corner] *= scalar_scale;
        }
        if (cmd->kind == UMBER_TEXT || cmd->kind == UMBER_SHADOW ||
            cmd->kind == UMBER_BORDER || cmd->kind == UMBER_ARC) {
            cmd->p[0] *= scalar_scale;
        }
    }
    return (umber_frame){.commands = s->commands, .count = s->count, .clear = c.background,
                         .clips = s->clip_count ? s->clips : NULL, .clip_count = s->clip_count};
}

umber *studio_graphics(umber_backend *backend, char *why, size_t capacity) {
    const char *path = getenv("DEPOSE_INDICATOR_FONT");
    char font[4096];
    long index = 0;
    if (!path) {
        FILE *match = popen("fc-match -f '%{file}\\t%{index}\\n' sans-serif", "r");
        if (match) {
            if (fgets(font, sizeof(font), match)) {
                char *tab = strrchr(font, '\t');
                if (tab) {
                    *tab = '\0';
                    index = strtol(tab + 1, NULL, 10);
                    path = font;
                }
            }
            pclose(match);
        }
    }
    if (!path) {
        snprintf(why, capacity, "Cannot find a font for indicator customization");
        return NULL;
    }
    umber_face face = {.path = path, .index = (int)index, .weight = 400};
    return umber_open(backend, &face, 1, why, capacity);
}

static bool write_ppm(const char *path, umber_target *target, int width, int height) {
    size_t size = (size_t)width * (size_t)height * 4;
    uint8_t *rgba = malloc(size);
    if (!rgba) {
        return false;
    }
    bool result = false;
    if (umber_target_read(target, rgba, size)) {
        FILE *file = fopen(path, "wb");
        if (file) {
            result = fprintf(file, "P6\n%d %d\n255\n", width, height) > 0;
            for (size_t i = 0; i < size && result; i += 4) {
                result = fwrite(rgba + i, 1, 3, file) == 3;
            }
            if (fclose(file) != 0) {
                result = false;
            }
        }
    }
    free(rgba);
    return result;
}

static int offscreen(struct studio *s, const char *path, int width, int height, float display_scale) {
    int result = 1;
    char why[512] = "";
    const umber_vulkan_options options = {.frames_in_flight = 1, .validation = true, .cpu_retry = true};
    umber_backend *backend = umber_vulkan_open(&options, why, sizeof(why));
    umber *graphics = backend ? studio_graphics(backend, why, sizeof(why)) : NULL;
    umber_target *target = graphics ? umber_offscreen_target(backend, width, height, why, sizeof(why)) : NULL;
    if (target) {
        studio_frame(s, graphics, width, height, display_scale, display_scale, 0.0);
        umber_frame frame = studio_frame(s, graphics, width, height, display_scale, display_scale, 0.45);
        umber_record record;
        umber_target_capture(target);
        bool drawn = umber_draw(graphics, target, &frame, &record) && umber_finish(graphics, &record);
        bool written = drawn && write_ppm(path, target, width, height);
        umber_target_close(target);
        target = NULL;
        uint32_t errors = 0, warnings = 0;
        umber_vulkan_validation(backend, &errors, &warnings);
        if (drawn) {
            fprintf(stderr, "Vulkan errors=%u warnings=%u texts_past_box=%u\n",
                    errors, warnings, record.texts_past_box);
        }
        result = !written || errors || (drawn && record.texts_past_box);
    } else {
        fprintf(stderr, "Indicator customizer: %s\n", why);
    }
    umber_target_close(target);
    umber_close(graphics);
    umber_backend_close(backend);
    return result;
}

int main(int argc, char **argv) {
    struct studio s = {.running = true};
    struct json_object *options = NULL;
    const char *output = NULL, *scheme = NULL;
    enum phase phase = RECORDING;
    int width = STUDIO_WIDTH, height = STUDIO_HEIGHT;
    float display_scale = 1.0f;
    for (int i = 1; i < argc; i++) {
        if (i + 1 == argc) {
            goto usage;
        }
        if (strcmp(argv[i], "--offscreen-ppm") == 0) {
            output = argv[++i];
        } else if (strcmp(argv[i], "--scheme") == 0) {
            scheme = argv[++i];
            if (strcmp(scheme, "dark") != 0 && strcmp(scheme, "light") != 0) {
                goto usage;
            }
        } else if (strcmp(argv[i], "--phase") == 0) {
            const char *name = argv[++i];
            phase = (enum phase)(STARTING + choice(name, phase_ids, 5));
            if (strcmp(name, phase_ids[phase - STARTING]) != 0) {
                goto usage;
            }
        } else if (strcmp(argv[i], "--size") == 0) {
            char extra = 0;
            if (sscanf(argv[++i], "%dx%d%c", &width, &height, &extra) != 2 ||
                width < 1 || width > 8192 || height < 1 || height > 8192) {
                goto usage;
            }
        } else if (strcmp(argv[i], "--scale") == 0) {
            char *end = NULL;
            display_scale = strtof(argv[++i], &end);
            if (!end || *end != '\0' || !isfinite(display_scale) || display_scale < 0.25f || display_scale > 8.0f) {
                goto usage;
            }
        } else if (!options && strcmp(argv[i], "--options") == 0) {
            options = json_tokener_parse(argv[++i]);
            if (!json_object_is_type(options, json_type_object)) {
                goto usage;
            }
        } else {
            goto usage;
        }
    }
    s.config = member(options, "config");
    s.config = json_object_is_type(s.config, json_type_object) ? json_object_get(s.config) : json_object_new_object();
    for (int i = 0; i < 6; i++) {
        for (int light = 0; light < 2; light++) {
            struct json_object *palette = json_tokener_parse(studio_presets[i][light]);
            s.presets[i][light] = light ? theme_default_light() : theme_default_dark();
            theme_from_json(&s.presets[i][light], palette);
            json_object_put(palette);
        }
    }
    s.preset = choice(string(s.config, "preset", "default"), preset_ids, 6);
    s.portal_scheme = choice(string(options, "portal_scheme", ""), appearance_ids, 3);
    const char *appearance = string(s.config, "appearance", "system");
    s.light = scheme ? strcmp(scheme, "light") == 0 :
              strcmp(appearance, "system") == 0 ? s.portal_scheme == 2 : strcmp(appearance, "light") == 0;
    s.backdrop = s.light;
    refresh_theme(&s);
    double now = output ? 0.0 : studio_now();
    motion_show(&s.motion, phase, now);
    choose_phase(&s, phase, now);
    int result = output ? offscreen(&s, output, width, height, display_scale) : studio_window(&s);
    json_object_put(s.config);
    json_object_put(options);
    return result;

usage:
    fprintf(stderr, "Usage: depose-indicator-customize [--offscreen-ppm PATH] [--scheme dark|light] [--phase PHASE] [--size WxH] [--scale S]\n");
    json_object_put(options);
    return 2;
}
