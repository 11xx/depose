#define _POSIX_C_SOURCE 200809L
#include "customize.h"
#include "draw.h"
#include "picker.h"
#include "studio_presets.h"

#include <json-c/json.h>
#include <linux/input-event-codes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <umber_vulkan.h>

enum { STUDIO_WIDTH = 760, STUDIO_HEIGHT = 600 };

enum control {
    NO_CONTROL, SYSTEM, DARK, LIGHT, EDIT_DARK, EDIT_LIGHT, BACKDROP_DARK, BACKDROP_LIGHT,
    PHASE_FIRST, PHASE_LAST = PHASE_FIRST + 4,
    PRESET_FIRST, PRESET_LAST = PRESET_FIRST + 5,
    SLOT_FIRST, SLOT_LAST = SLOT_FIRST + 7,
    ACCENT_RIM, ACCENT_GLYPH,
    BLUR, OPACITY, MARGIN, SHEEN, REDUCED,
    PICK_SV, PICK_HUE, PICK_ALPHA, OVERLAY, RESET, CANCEL, SAVE, CONTROL_COUNT
};

struct control_box {
    float x, y, w, h;
};

struct studio {
    struct json_object *config;
    struct theme presets[6][2];
    struct theme theme;
    int portal_scheme;
    bool light, backdrop, accent_glyph, running;
    enum control focus, hover, pressed, sliding;
    int slot, preset;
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
static const char *const phase_captions[] = {"", "A sample dictation caption", "Preparing transcript",
                                             "Transcript delivered", "Delivery failed"};
static const char *const slot_names[] = {"Surface", "Caption", "Text", "Glyph", "Rim", "Processing",
                                         "Delivered", "Failed"};
static const char *const color_ids[] = {"surface", "caption_surface", "text", "glyph", "rim_idle",
                                        "rim_processing", "rim_delivered", "rim_failed"};
static const char *const alpha_ids[] = {"surface_alpha", "caption_alpha"};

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
    for (int i = 0; i < count; i++)
        if (strcmp(value, names[i]) == 0)
            return i;
    return 0;
}

static struct theme resolve(const struct studio *s, bool light) {
    struct theme theme = s->presets[s->preset][light];
    theme_from_json(&theme, s->config);
    struct json_object *overrides = member(s->config, scheme_ids[light]);
    if (overrides)
        theme_from_json(&theme, overrides);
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
                      s->slot == 1 ? s->theme.caption_alpha : 1;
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
    if (s->accent_glyph && s->slot >= 6)
        key = s->slot == 6 ? "delivered_glyph" : "failed_glyph";
    if (channel == PICKER_ALPHA) {
        if (s->slot >= 2)
            return;
        s->picker.alpha = fmaxf(.2f, s->picker.alpha);
        double alpha = round((double)s->picker.alpha * 100) / 100;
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
    return time.tv_sec + time.tv_nsec / 1e9;
}

static void choose_phase(struct studio *s, enum phase phase, double now) {
    s->status.phase = phase;
    snprintf(s->status.caption, sizeof(s->status.caption), "%s", phase_captions[phase - STARTING]);
    motion_phase(&s->motion, phase, now);
}

static void emit(struct studio *s, bool save) {
    struct json_object *message = json_object_new_object();
    set_config(message, "action", save ? "save" : "preview");
    if (save) {
        json_object_object_add(message, "config", json_object_get(s->config));
    } else {
        int phase = s->status.phase - STARTING;
        set_config(message, "phase", phase_ids[phase]);
        set_config(message, "text", phase_captions[phase]);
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
        choose_phase(s, STARTING + (id - PHASE_FIRST), studio_now());
    } else if (id >= PRESET_FIRST && id <= PRESET_LAST) {
        s->preset = id - PRESET_FIRST;
        set_config(s->config, "preset", preset_ids[s->preset]);
    } else if (id >= SLOT_FIRST && id <= SLOT_LAST) {
        s->slot = id - SLOT_FIRST;
        s->accent_glyph = false;
    } else if (id == ACCENT_RIM || id == ACCENT_GLYPH) {
        s->accent_glyph = id == ACCENT_GLYPH;
    } else if (id == REDUCED) {
        json_object_object_add(s->config, "reduced_motion", json_object_new_boolean(!s->theme.reduced_motion));
    } else if (id == RESET) {
        json_object_object_del(s->config, scheme_ids[s->light]);
        const char *const keys[] = {"shadow_blur", "shadow_opacity", "bottom_margin", "reduced_motion"};
        for (size_t i = 0; i < sizeof(keys) / sizeof(keys[0]); i++)
            json_object_object_del(s->config, keys[i]);
    } else if (id == OVERLAY || id == SAVE) {
        emit(s, id == SAVE);
    }
    if (id == CANCEL || id == SAVE)
        s->running = false;
    refresh_theme(s);
}

static void slider(struct studio *s, enum control id, float position) {
    struct control_box box = s->controls[id];
    float t = fminf(1, fmaxf(0, (position - box.x) / box.w));
    if (id == MARGIN) {
        json_object_object_add(s->config, "bottom_margin", json_object_new_int(lroundf(300 * t)));
    } else {
        const char *name = id == BLUR ? "shadow_blur" : id == OPACITY ? "shadow_opacity" : "sheen_alpha";
        double value = id == BLUR ? round(t * 180) / 10 :
                       id == OPACITY ? round(t * 85) / 100 : round(t * 50) / 100;
        json_object_object_add(id == SHEEN ? overrides(s) : s->config, name, json_object_new_double(value));
    }
    s->theme = resolve(s, s->light);
}

static bool is_slider(enum control id) {
    return id >= BLUR && id <= SHEEN;
}

static bool is_picker_bar(enum control id) {
    return id == PICK_HUE || id == PICK_ALPHA;
}

static enum control hit(const struct studio *s, float x, float y) {
    for (enum control id = SYSTEM; id < CONTROL_COUNT; id++) {
        struct control_box b = s->controls[id];
        if (!b.w)
            continue;
        float pad_x = is_slider(id) || is_picker_bar(id) ? 7.f : 0.f;
        float pad_y = is_picker_bar(id) ? 3.f : 0.f;
        if (x >= b.x - pad_x && x <= b.x + b.w + pad_x && y >= b.y - pad_y && y <= b.y + b.h + pad_y)
            return id;
    }
    return NO_CONTROL;
}

static void arrow(struct studio *s, enum control id, uint32_t key);

bool studio_pointer(struct studio *s, float x, float y, int button) {
    if (button < 0) {
        enum control prev = s->hover;
        s->hover = hit(s, x, y);
        if (s->sliding) {
            slider(s, s->sliding, x);
            return true;
        }
        if (umber_picker_pointer_move(&s->picker, x, y)) {
            update_picker(s, s->picker.drag);
            return true;
        }
        return s->hover != prev;
    } else if (button == 0) {
        enum control id = hit(s, x, y);
        s->hover = id;
        if (s->pressed && s->pressed == id)
            activate(s, id);
        s->sliding = s->pressed = NO_CONTROL;
        umber_picker_pointer_up(&s->picker);
    } else {
        enum control id = hit(s, x, y);
        s->hover = id;
        s->focus = id;
        if (umber_picker_pointer_down(&s->picker, x, y)) {
            update_picker(s, s->picker.drag);
        } else if (is_slider(id)) {
            s->sliding = id;
            slider(s, id, x);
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
    if (delta == 0 || s->sliding || s->picker.drag != PICKER_RELEASED)
        return false;
    if (!is_slider(s->hover) && !is_picker_bar(s->hover))
        return false;
    arrow(s, s->hover, delta < 0 ? KEY_RIGHT : KEY_LEFT);
    return true;
}

enum studio_cursor studio_cursor(const struct studio *s) {
    if (s->sliding || s->picker.drag == PICKER_HUE || s->picker.drag == PICKER_ALPHA)
        return STUDIO_CURSOR_GRABBING;
    if (s->picker.drag == PICKER_SV)
        return STUDIO_CURSOR_CROSSHAIR;
    if (s->pressed)
        return STUDIO_CURSOR_POINTER;
    if (s->hover == NO_CONTROL)
        return STUDIO_CURSOR_DEFAULT;
    if (s->hover == PICK_SV)
        return STUDIO_CURSOR_CROSSHAIR;
    if (is_slider(s->hover) || is_picker_bar(s->hover))
        return STUDIO_CURSOR_GRAB;
    return STUDIO_CURSOR_POINTER;
}

static void arrow(struct studio *s, enum control id, uint32_t key) {
    const int direction = key == KEY_LEFT || key == KEY_DOWN ? -1 : 1;
    if (id >= BLUR && id <= SHEEN) {
        float step = id == BLUR ? .5f / 18 : id == OPACITY ? .02f / .85f :
                     id == MARGIN ? 5.f / 300 : .02f / .5f;
        float t = id == BLUR ? s->theme.shadow_blur / 18 : id == OPACITY ? s->theme.shadow_opacity / .85f :
                  id == MARGIN ? s->theme.bottom_margin / 300.f : s->theme.sheen_alpha / .5f;
        struct control_box b = s->controls[id];
        slider(s, id, b.x + b.w * (t + direction * step));
    } else if (id == PICK_HUE) {
        s->picker.hue = fmodf(s->picker.hue + 360 + 5 * direction, 360);
        update_picker(s, PICKER_HUE);
    } else if (id == PICK_ALPHA) {
        s->picker.alpha = fminf(1, s->picker.alpha + direction * .02f);
        update_picker(s, PICKER_ALPHA);
    } else if (id == PICK_SV) {
        float *value = key == KEY_UP || key == KEY_DOWN ? &s->picker.value : &s->picker.saturation;
        *value = fminf(1, fmaxf(0, *value + direction * .02f));
        update_picker(s, PICKER_SV);
    }
}

void studio_key(struct studio *s, uint32_t key, bool shift) {
    if (key == KEY_ESC) {
        s->running = false;
    } else if (key == KEY_TAB) {
        int id = s->focus, step = shift ? -1 : 1;
        do {
            id = (id + step + CONTROL_COUNT) % CONTROL_COUNT;
        } while (id != (int)s->focus && !s->controls[id].w);
        s->focus = id;
    } else if (key == KEY_ENTER || key == KEY_SPACE) {
        if (s->focus && s->controls[s->focus].w)
            activate(s, s->focus);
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

#define RGB(hex) (((hex) & 255) << 16 | ((hex) & 0xff00) | ((hex) >> 16))
#define OPAQUE(hex) (0xff000000 | RGB(hex))

static struct chrome chrome(bool light) {
    return light ? (struct chrome){OPAQUE(0xf4f5f8), OPAQUE(0x172032), OPAQUE(0x4c5970), OPAQUE(0xc8d0de),
                                   OPAQUE(0xe9edf4), OPAQUE(0xdfe6f2), OPAQUE(0x98a8c2), OPAQUE(0xd5e3f6),
                                   OPAQUE(0x285793), OPAQUE(0x244e88), OPAQUE(0x1d4072)} :
                   (struct chrome){OPAQUE(0x151a24), OPAQUE(0xebf0fb), OPAQUE(0xb0bdd3), OPAQUE(0x414b61),
                                   OPAQUE(0x222a3a), OPAQUE(0x2a3448), OPAQUE(0x5c6a86), OPAQUE(0x303f57),
                                   OPAQUE(0x9bbff6), OPAQUE(0xa2c9ff), OPAQUE(0xb8d6ff)};
}

static umber_command *rect(struct studio *s, umber_kind kind, float x, float y, float w, float h,
                           float r, uint32_t color) {
    umber_command *c = &s->commands[s->count++];
    *c = (umber_command){.kind = kind, .x = x, .y = y, .w = w, .h = h, .colour = color,
                         .radii = {r, r, r, r}};
    return c;
}

static void label(struct studio *s, const char *text, float x, float y, float w, float size, uint32_t color) {
    umber_command *c = rect(s, UMBER_TEXT, x, y, w, size * 1.45f, 0, color);
    c->text = text;
    c->length = strlen(text);
    c->p[0] = size;
    c->p[1] = 400;
}

static void outline(struct studio *s, struct control_box b, float radius, uint32_t color) {
    rect(s, UMBER_BORDER, b.x, b.y, b.w, b.h, radius, color)->p[0] = 1;
}

static void button(struct studio *s, umber *g, float scale, struct chrome c, enum control id, const char *text,
                   struct control_box b, bool active, uint32_t swatch) {
    s->controls[id] = b;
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
    rect(s, UMBER_FILL, b.x, b.y, b.w, b.h, 5, fill);
    outline(s, b, 5, border);
    float inset = 9, width = b.w - inset - 3;
    if (swatch) {
        rect(s, UMBER_FILL, b.x + 7, b.y + (b.h - 12) / 2, 12, 12, 3, swatch);
        inset = 25;
        width = b.w - inset - 3;
    } else if (g && scale > 0) {
        umber_extent extent = umber_measure(g, text, (uint32_t)strlen(text), 13 * scale, 400, 0, 0, NULL, 0);
        float text_width = extent.width / scale;
        inset = fmaxf(4, (b.w - text_width) / 2);
        width = fmaxf(b.w - inset - 2, text_width + 2);
    }
    label(s, text, b.x + inset, b.y + (b.h - 13 * 1.45f) / 2, width, 13,
          primary ? (s->light ? OPAQUE(0xffffff) : OPAQUE(0x172032)) : c.ink);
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

static void pill_preview(struct studio *s, umber *g, float ui_scale, float offset_x, float offset_y,
                         float display_scale, double now, uint32_t *pill_begin, uint32_t *pill_end) {
    uint32_t from = s->backdrop ? OPAQUE(0xf0f4fb) : OPAQUE(0x252e41);
    uint32_t to = s->backdrop ? OPAQUE(0xccdaeb) : OPAQUE(0x111522);
    umber_command *stage = rect(s, UMBER_GRADIENT, 24, 82, 712, 153, 9, from);
    stage->colour2 = to;
    stage->p[0] = 30;

    float stage_x = 24 * ui_scale + offset_x;
    float stage_y = 82 * ui_scale + offset_y;
    float stage_w = 712 * ui_scale;
    float stage_h = 153 * ui_scale;
    s->clips[0] = (int32_t)floorf(stage_x);
    s->clips[1] = (int32_t)floorf(stage_y);
    s->clips[2] = (int32_t)ceilf(stage_x + stage_w) - s->clips[0];
    s->clips[3] = (int32_t)ceilf(stage_y + stage_h) - s->clips[1];
    s->clip_count = 1;

    float pill_scale = display_scale > 0 ? display_scale : 1.f;
    float pill_x = roundf(stage_x + (stage_w - WIDTH * pill_scale) / 2);
    float pill_y = roundf(stage_y + (stage_h - HEIGHT * pill_scale) / 2);

    if (s->status.phase == RECORDING) {
        double t = s->theme.reduced_motion ? 1 : now - s->motion.phase_at;
        for (int i = 0; i < LEVELS; i++) {
            float sample = .50f + .46f * sinf((float)t * 8 - i * .61f);
            s->status.levels[i] = sample * sample * (1 - .045f * abs(i - LEVELS / 2));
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
    button(s, g, ui_scale, backdrop, BACKDROP_DARK, "Dark", (struct control_box){600, 94, 54, 25}, !s->backdrop, 0);
    button(s, g, ui_scale, backdrop, BACKDROP_LIGHT, "Light", (struct control_box){660, 94, 64, 25}, s->backdrop, 0);
}

static void slider_ui(struct studio *s, struct chrome c, enum control id, const char *title,
                      float y, float value, float max) {
    int index = id - BLUR;
    char *text = s->slider_text[index];
    if (id == OPACITY || id == SHEEN)
        snprintf(text, sizeof(s->slider_text[index]), "%d%%", (int)lroundf(100 * value));
    else if (id == BLUR)
        snprintf(text, sizeof(s->slider_text[index]), "%.1f px", (double)value);
    else
        snprintf(text, sizeof(s->slider_text[index]), "%d px", (int)value);
    label(s, title, 24, y, 111, 13, c.ink);
    label(s, text, 416, y, 66, 13, c.quiet);
    float x = 139, w = 262, t = fminf(1, value / max);
    struct control_box b = {x, y, w, 21};
    s->controls[id] = b;
    bool hot = s->sliding == id || (s->hover == id && !s->sliding && !s->pressed && s->picker.drag == PICKER_RELEASED);
    float thumb = hot ? 12.f : 10.f;
    rect(s, UMBER_FILL, x, y + 8, w, 4, 2, c.border);
    rect(s, UMBER_FILL, x, y + 8, w * t, 4, 2, hot ? c.tint_hover : c.tint);
    rect(s, UMBER_FILL, x + w * t - thumb / 2, y + 10 - thumb / 2, thumb, thumb, thumb / 2,
         hot ? c.tint_hover : c.tint);
    if (s->focus == id)
        outline(s, (struct control_box){x - 8, y - 1, w + 16, 22}, 5, c.focus);
}

static void picker_control(struct studio *s, struct chrome c, enum control id, struct umber_picker_box b) {
    struct control_box box = {b.x, b.y, b.w, b.h};
    s->controls[id] = box;
    if (s->focus == id)
        outline(s, (struct control_box){box.x - 4, box.y - 4, box.w + 8, box.h + 8}, 3, c.focus);
}

static void editor(struct studio *s, umber *g, float scale, struct chrome c) {
    const int widths[] = {67, 58, 67, 80, 57, 111};
    float x = 24;
    label(s, "Presets", x, 288, 100, 14, c.quiet);
    for (int i = 0; i < 6; i++) {
        button(s, g, scale, c, PRESET_FIRST + i, preset_names[i],
               (struct control_box){x, 310, widths[i], 26}, s->preset == i, 0);
        x += widths[i] + 4;
    }

    label(s, "Palette colors", 24, 347, 155, 14, c.quiet);
    uint32_t colors[8];
    slot_colors(&s->theme, colors, s->accent_glyph);
    for (int i = 0; i < 8; i++)
        button(s, g, scale, c, SLOT_FIRST + i, slot_names[i], (struct control_box){24 + i % 4 * 115,
               369 + i / 4 * 31, 108, 26}, s->slot == i, colors[i] | 0xff000000);

    slider_ui(s, c, BLUR, "Shadow blur", 433, s->theme.shadow_blur, 18);
    slider_ui(s, c, OPACITY, "Shadow opacity", 459, s->theme.shadow_opacity, .85f);
    slider_ui(s, c, MARGIN, "Bottom margin", 485, s->theme.bottom_margin, 300);
    button(s, g, scale, c, REDUCED, "Reduced motion", (struct control_box){24, 515, 135, 26},
           s->theme.reduced_motion, 0);
    if (s->slot == 0) {
        label(s, "Sheen", 171, 518, 59, 13, c.ink);
        struct control_box b = {225, 515, 174, 24};
        s->controls[SHEEN] = b;
        float t = s->theme.sheen_alpha * 2;
        bool hot = s->sliding == SHEEN ||
                   (s->hover == SHEEN && !s->sliding && !s->pressed && s->picker.drag == PICKER_RELEASED);
        float thumb = hot ? 12.f : 10.f;
        rect(s, UMBER_FILL, b.x, b.y + 11, b.w, 4, 2, c.border);
        rect(s, UMBER_FILL, b.x, b.y + 11, b.w * t, 4, 2, hot ? c.tint_hover : c.tint);
        rect(s, UMBER_FILL, b.x + b.w * t - thumb / 2, b.y + 13 - thumb / 2, thumb, thumb, thumb / 2,
             hot ? c.tint_hover : c.tint);
        snprintf(s->slider_text[3], sizeof(s->slider_text[3]), "%d%%", (int)lroundf(100 * s->theme.sheen_alpha));
        label(s, s->slider_text[3], 416, 518, 66, 13, c.quiet);
        if (s->focus == SHEEN)
            outline(s, b, 4, c.focus);
    }

    rect(s, UMBER_FILL, 491, 288, 1, 251, 0, c.border);
    label(s, slot_names[s->slot], 509, 288, 118, 14, c.ink);
    if (s->slot >= 6) {
        button(s, g, scale, c, ACCENT_RIM, "Rim", (struct control_box){630, 283, 43, 25}, !s->accent_glyph, 0);
        button(s, g, scale, c, ACCENT_GLYPH, "Glyph", (struct control_box){677, 283, 59, 25}, s->accent_glyph, 0);
    }
    umber_picker_layout(&s->picker, 509, 314, 218, 224, s->slot < 2);
    s->count += umber_picker_draw(&s->picker, s->commands + s->count, c.ink);
    picker_control(s, c, PICK_SV, s->picker.sv);
    picker_control(s, c, PICK_HUE, s->picker.hue_bar);
    if (s->picker.opacity)
        picker_control(s, c, PICK_ALPHA, s->picker.alpha_bar);
}

umber_frame studio_frame(struct studio *s, umber *graphics, int w, int h, float display_scale, double now) {
    s->count = 0;
    s->clip_count = 0;
    memset(s->controls, 0, sizeof(s->controls));
    memset(s->clips, 0, sizeof(s->clips));
    float scale = fminf(w / (float)STUDIO_WIDTH, h / (float)STUDIO_HEIGHT);
    float x = (w - STUDIO_WIDTH * scale) / 2, y = (h - STUDIO_HEIGHT * scale) / 2;
    struct chrome c = chrome(s->light);
    int appearance = choice(string(s->config, "appearance", "system"), appearance_ids, 3);
    label(s, "Dictation indicator", 24, 24, 240, 22, c.ink);
    label(s, "Appearance", 250, 13, 130, 12, c.quiet);
    const char *const desktop[] = {"Editing palette · system default", "Editing palette · system dark",
                                  "Editing palette · system light"};
    label(s, desktop[s->portal_scheme], 492, 13, 244, 12, c.quiet);
    for (int i = 0; i < 3; i++)
        button(s, graphics, scale, c, SYSTEM + i, appearance_names[i], (struct control_box){250 + 70 * i, 33, 65, 30},
               appearance == i, 0);
    button(s, graphics, scale, c, EDIT_DARK, "Dark Palette", (struct control_box){492, 33, 116, 30}, !s->light, 0);
    button(s, graphics, scale, c, EDIT_LIGHT, "Light Palette", (struct control_box){614, 33, 122, 30}, s->light, 0);
    uint32_t pill_begin = 0, pill_end = 0;
    pill_preview(s, graphics, scale, x, y, display_scale, now, &pill_begin, &pill_end);
    for (int i = 0; i < 5; i++)
        button(s, graphics, scale, c, PHASE_FIRST + i, phase_names[i],
               (struct control_box){24 + i * 144, 245, 136, 30}, s->status.phase == (enum phase)(STARTING + i), 0);
    editor(s, graphics, scale, c);

    rect(s, UMBER_FILL, 24, 551, 712, 1, 0, c.border);
    button(s, graphics, scale, c, OVERLAY, "Test on Overlay", (struct control_box){24, 562, 136, 28}, false, 0);
    button(s, graphics, scale, c, RESET, "Reset", (struct control_box){472, 562, 82, 28}, false, 0);
    button(s, graphics, scale, c, CANCEL, "Cancel", (struct control_box){563, 562, 82, 28}, false, 0);
    button(s, graphics, scale, c, SAVE, "Save", (struct control_box){654, 562, 82, 28}, false, 0);

    for (uint32_t i = 0; i < s->count; i++) {
        if (i >= pill_begin && i < pill_end)
            continue;
        umber_command *cmd = &s->commands[i];
        cmd->x = cmd->x * scale + x;
        cmd->y = cmd->y * scale + y;
        cmd->w *= scale;
        cmd->h *= scale;
        for (int corner = 0; corner < 4; corner++)
            cmd->radii[corner] *= scale;
        if (cmd->kind == UMBER_TEXT || cmd->kind == UMBER_SHADOW ||
            cmd->kind == UMBER_BORDER || cmd->kind == UMBER_ARC)
            cmd->p[0] *= scale;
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
    umber_face face = {.path = path, .index = index, .weight = 400};
    return umber_open(backend, &face, 1, why, capacity);
}

static bool write_ppm(const char *path, umber_target *target, int width, int height) {
    size_t size = (size_t)width * (size_t)height * 4;
    uint8_t *rgba = malloc(size);
    if (!rgba)
        return false;
    bool result = false;
    if (umber_target_read(target, rgba, size)) {
        FILE *file = fopen(path, "wb");
        if (file) {
            result = fprintf(file, "P6\n%d %d\n255\n", width, height) > 0;
            for (size_t i = 0; i < size && result; i += 4)
                result = fwrite(rgba + i, 1, 3, file) == 3;
            if (fclose(file) != 0)
                result = false;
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
        studio_frame(s, graphics, width, height, display_scale, .30);
        umber_frame frame = studio_frame(s, graphics, width, height, display_scale, .45);
        umber_record record;
        umber_target_capture(target);
        bool drawn = umber_draw(graphics, target, &frame, &record) && umber_finish(graphics, &record);
        bool written = drawn && write_ppm(path, target, width, height);
        umber_target_close(target);
        target = NULL;
        uint32_t errors = 0, warnings = 0;
        umber_vulkan_validation(backend, &errors, &warnings);
        if (drawn)
            fprintf(stderr, "Vulkan errors=%u warnings=%u texts_past_box=%u\n",
                    errors, warnings, record.texts_past_box);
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
    float display_scale = 1.f;
    for (int i = 1; i < argc; i++) {
        if (i + 1 == argc)
            goto usage;
        if (strcmp(argv[i], "--offscreen-ppm") == 0)
            output = argv[++i];
        else if (strcmp(argv[i], "--scheme") == 0) {
            scheme = argv[++i];
            if (strcmp(scheme, "dark") != 0 && strcmp(scheme, "light") != 0)
                goto usage;
        } else if (strcmp(argv[i], "--phase") == 0) {
            const char *name = argv[++i];
            phase = STARTING + choice(name, phase_ids, 5);
            if (strcmp(name, phase_ids[phase - STARTING]) != 0)
                goto usage;
        } else if (strcmp(argv[i], "--size") == 0) {
            char extra = 0;
            if (sscanf(argv[++i], "%dx%d%c", &width, &height, &extra) != 2 ||
                width < 1 || width > 8192 || height < 1 || height > 8192)
                goto usage;
        } else if (strcmp(argv[i], "--scale") == 0) {
            char *end = NULL;
            display_scale = strtof(argv[++i], &end);
            if (!end || *end != '\0' || !isfinite(display_scale) || display_scale < .25f || display_scale > 8.f)
                goto usage;
        } else if (!options && strcmp(argv[i], "--options") == 0) {
            options = json_tokener_parse(argv[++i]);
            if (!json_object_is_type(options, json_type_object))
                goto usage;
        } else
            goto usage;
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
    double now = output ? 0 : studio_now();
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
