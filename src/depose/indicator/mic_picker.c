#define _POSIX_C_SOURCE 200809L
#include "customize.h"

#include <json-c/json.h>
#include <linux/input-event-codes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <umber_vulkan.h>

enum {
    PICKER_WIDTH = 540,
    PICKER_HEIGHT = 374,
    PICKER_MIN_WIDTH = 460,
    PICKER_MIN_HEIGHT = 330,
    MAX_ITEMS = 64,
    MAX_VISIBLE = 4,
    MAX_TEXT = 256,
};

enum control {
    NO_CONTROL,
    DROPDOWN,
    USE_DEFAULT,
    CANCEL,
    SAVE,
    ITEM_FIRST,
    ITEM_LAST = ITEM_FIRST + MAX_VISIBLE - 1,
    CONTROL_COUNT
};

struct control_box {
    float x, y, w, h;
};

struct item {
    bool is_default;
    bool available;
    char name[MAX_TEXT];
    char title[MAX_TEXT];
    char subtitle[MAX_TEXT];
};

struct studio {
    struct item items[MAX_ITEMS];
    int item_count;
    int selected;
    int scroll;
    bool open;
    bool light;
    bool running;
    char config_hint[MAX_TEXT];
    enum control focus;
    enum control hover;
    enum control pressed;
    struct control_box controls[CONTROL_COUNT];
    struct control_box menu_box;
    umber_command commands[192];
    uint32_t count;
    char draw_text[24][MAX_TEXT];
    int text_used;
};

struct chrome {
    uint32_t background, ink, quiet, border, button, hover, hover_border, selected, focus, tint, tint_hover;
    uint32_t menu_bg, ok, warn;
};

#define RGB(hex) (((hex) & 255) << 16 | ((hex) & 0xff00) | ((hex) >> 16))
#define OPAQUE(hex) (0xff000000 | RGB(hex))

static struct chrome chrome(bool light) {
    return light ? (struct chrome){OPAQUE(0xf4f5f8), OPAQUE(0x172032), OPAQUE(0x4c5970), OPAQUE(0xc8d0de),
                                   OPAQUE(0xe9edf4), OPAQUE(0xdfe6f2), OPAQUE(0x98a8c2), OPAQUE(0xd5e3f6),
                                   OPAQUE(0x285793), OPAQUE(0x244e88), OPAQUE(0x1d4072),
                                   OPAQUE(0xffffff), OPAQUE(0x18724a), OPAQUE(0xaa2942)} :
                   (struct chrome){OPAQUE(0x151a24), OPAQUE(0xebf0fb), OPAQUE(0xb0bdd3), OPAQUE(0x414b61),
                                   OPAQUE(0x222a3a), OPAQUE(0x2a3448), OPAQUE(0x5c6a86), OPAQUE(0x303f57),
                                   OPAQUE(0x9bbff6), OPAQUE(0xa2c9ff), OPAQUE(0xb8d6ff),
                                   OPAQUE(0x1c2331), OPAQUE(0x5ce0a0), OPAQUE(0xff6b6b)};
}

struct studio_window_spec studio_spec(const struct studio *studio) {
    (void)studio;
    return (struct studio_window_spec){
        .app_id = "depose-mic-picker",
        .title = "Dictation microphone",
        .label = "Microphone picker",
        .width = PICKER_WIDTH,
        .height = PICKER_HEIGHT,
        .min_width = PICKER_MIN_WIDTH,
        .min_height = PICKER_MIN_HEIGHT,
    };
}

double studio_now(void) {
    struct timespec time;
    clock_gettime(CLOCK_MONOTONIC, &time);
    return time.tv_sec + time.tv_nsec / 1e9;
}

bool studio_running(const struct studio *s) {
    return s->running;
}

bool studio_animate(const struct studio *s, double now) {
    (void)s;
    (void)now;
    return false;
}

static void clamp_scroll(struct studio *s) {
    int max_scroll = s->item_count > MAX_VISIBLE ? s->item_count - MAX_VISIBLE : 0;
    if (s->scroll < 0)
        s->scroll = 0;
    if (s->scroll > max_scroll)
        s->scroll = max_scroll;
}

static void reveal_selected(struct studio *s) {
    if (s->selected < s->scroll)
        s->scroll = s->selected;
    else if (s->selected >= s->scroll + MAX_VISIBLE)
        s->scroll = s->selected - MAX_VISIBLE + 1;
    clamp_scroll(s);
}

static void emit_save(const struct studio *s) {
    struct json_object *message = json_object_new_object();
    json_object_object_add(message, "action", json_object_new_string("save"));
    const struct item *chosen = &s->items[s->selected];
    if (chosen->is_default)
        json_object_object_add(message, "source", NULL);
    else
        json_object_object_add(message, "source", json_object_new_string(chosen->name));
    puts(json_object_to_json_string_ext(message, JSON_C_TO_STRING_PLAIN));
    fflush(stdout);
    json_object_put(message);
}

static void select_item(struct studio *s, int index) {
    if (index >= 0 && index < s->item_count) {
        s->selected = index;
        reveal_selected(s);
    }
    s->open = false;
    s->focus = DROPDOWN;
}

static void activate(struct studio *s, enum control id) {
    if (id == DROPDOWN) {
        s->open = !s->open;
        if (s->open)
            reveal_selected(s);
    } else if (id >= ITEM_FIRST && id <= ITEM_LAST) {
        select_item(s, s->scroll + (int)(id - ITEM_FIRST));
    } else if (id == USE_DEFAULT) {
        s->selected = 0;
        s->open = false;
        reveal_selected(s);
    } else if (id == SAVE) {
        emit_save(s);
        s->running = false;
    } else if (id == CANCEL) {
        s->running = false;
    }
}

static bool contains(struct control_box b, float x, float y) {
    return b.w > 0 && x >= b.x && x <= b.x + b.w && y >= b.y && y <= b.y + b.h;
}

static enum control hit(const struct studio *s, float x, float y) {
    if (s->open) {
        for (enum control id = ITEM_FIRST; id <= ITEM_LAST; id++) {
            if (contains(s->controls[id], x, y))
                return id;
        }
        if (contains(s->controls[DROPDOWN], x, y))
            return DROPDOWN;
        return NO_CONTROL;
    }
    for (enum control id = DROPDOWN; id <= SAVE; id++) {
        if (contains(s->controls[id], x, y))
            return id;
    }
    return NO_CONTROL;
}

bool studio_pointer(struct studio *s, float x, float y, int button) {
    if (button < 0) {
        enum control prev = s->hover;
        s->hover = hit(s, x, y);
        return s->hover != prev;
    }
    if (button == 0) {
        enum control id = hit(s, x, y);
        s->hover = id;
        if (s->pressed && s->pressed == id)
            activate(s, id);
        s->pressed = NO_CONTROL;
        return true;
    }
    enum control id = hit(s, x, y);
    s->hover = id;
    if (s->open && id == NO_CONTROL && !contains(s->menu_box, x, y)) {
        s->open = false;
        s->pressed = NO_CONTROL;
        s->focus = DROPDOWN;
        return true;
    }
    if (id != NO_CONTROL) {
        s->focus = id >= ITEM_FIRST ? DROPDOWN : id;
        s->pressed = id;
    }
    return true;
}

bool studio_pointer_leave(struct studio *s) {
    bool changed = s->hover != NO_CONTROL || s->pressed != NO_CONTROL;
    s->hover = NO_CONTROL;
    s->pressed = NO_CONTROL;
    return changed;
}

bool studio_scroll(struct studio *s, float delta) {
    if (delta == 0 || !s->open || s->item_count <= MAX_VISIBLE)
        return false;
    int prev = s->scroll;
    s->scroll += delta > 0 ? 1 : -1;
    clamp_scroll(s);
    return s->scroll != prev;
}

enum studio_cursor studio_cursor(const struct studio *s) {
    if (s->pressed || s->hover != NO_CONTROL)
        return STUDIO_CURSOR_POINTER;
    return STUDIO_CURSOR_DEFAULT;
}

void studio_key(struct studio *s, uint32_t key, bool shift) {
    if (key == KEY_ESC) {
        if (s->open) {
            s->open = false;
            s->focus = DROPDOWN;
        } else {
            s->running = false;
        }
        return;
    }
    if (key == KEY_TAB) {
        if (s->open) {
            s->open = false;
            s->focus = DROPDOWN;
            return;
        }
        static const enum control order[] = {DROPDOWN, USE_DEFAULT, CANCEL, SAVE};
        int pos = 0;
        for (int i = 0; i < 4; i++) {
            if (order[i] == s->focus)
                pos = i;
        }
        s->focus = order[(pos + (shift ? 3 : 1)) % 4];
        return;
    }
    if (key == KEY_UP || key == KEY_DOWN) {
        if (s->open || s->focus == DROPDOWN || s->focus == NO_CONTROL) {
            int next = s->selected + (key == KEY_DOWN ? 1 : -1);
            if (next < 0)
                next = 0;
            if (next >= s->item_count)
                next = s->item_count - 1;
            s->selected = next;
            reveal_selected(s);
            s->focus = DROPDOWN;
        }
        return;
    }
    if (key == KEY_ENTER || key == KEY_SPACE) {
        if (s->open) {
            s->open = false;
            s->focus = DROPDOWN;
        } else if (s->focus != NO_CONTROL) {
            activate(s, s->focus);
        } else {
            activate(s, DROPDOWN);
        }
    }
}

static umber_command *rect(struct studio *s, umber_kind kind, float x, float y, float w, float h,
                           float r, uint32_t color) {
    umber_command *c = &s->commands[s->count++];
    *c = (umber_command){.kind = kind, .x = x, .y = y, .w = w, .h = h, .colour = color,
                         .radii = {r, r, r, r}};
    return c;
}

static void outline(struct studio *s, struct control_box b, float radius, uint32_t color) {
    rect(s, UMBER_BORDER, b.x, b.y, b.w, b.h, radius, color)->p[0] = 1;
}

static const char *fit_text(struct studio *s, umber *g, float scale, float size, float max_w, const char *text) {
    if (!g || scale <= 0 || s->text_used >= 24)
        return text;
    char *dst = s->draw_text[s->text_used++];
    snprintf(dst, MAX_TEXT, "%s", text);
    size_t len = strlen(dst);
    float limit = fmaxf(10.f, max_w - 2.f);
    umber_extent ext = umber_measure(g, dst, (uint32_t)len, size * scale, 400, 0, 0, NULL, 0);
    if (ext.width / scale <= limit)
        return dst;
    while (len > 0) {
        len--;
        while (len > 0 && ((unsigned char)dst[len] & 0xc0) == 0x80)
            len--;
        if (len + 4 >= MAX_TEXT)
            continue;
        memcpy(dst + len, "...", 4);
        ext = umber_measure(g, dst, (uint32_t)(len + 3), size * scale, 400, 0, 0, NULL, 0);
        if (ext.width / scale <= limit)
            return dst;
    }
    snprintf(dst, MAX_TEXT, "...");
    return dst;
}

static void label(struct studio *s, const char *text, float x, float y, float w, float size, uint32_t color) {
    umber_command *c = rect(s, UMBER_TEXT, x, y, w, size * 1.45f, 0, color);
    c->text = text;
    c->length = strlen(text);
    c->p[0] = size;
    c->p[1] = 400;
}

static void button(struct studio *s, umber *g, float scale, struct chrome c, enum control id, const char *text,
                   struct control_box b, bool primary) {
    s->controls[id] = b;
    bool hovered = !s->open && s->hover == id && (!s->pressed || s->pressed == id);
    bool down = !s->open && s->pressed == id && s->hover == id;
    uint32_t fill = primary ? (hovered || down ? c.tint_hover : c.tint) :
                    down ? c.selected : hovered ? c.hover : c.button;
    uint32_t border = s->focus == id ? c.focus :
                      primary || down ? c.tint :
                      hovered ? c.hover_border : c.border;
    rect(s, UMBER_FILL, b.x, b.y, b.w, b.h, 5, fill);
    outline(s, b, 5, border);
    float inset = 8, width = b.w - 12;
    if (g && scale > 0) {
        umber_extent ext = umber_measure(g, text, (uint32_t)strlen(text), 13 * scale, 400, 0, 0, NULL, 0);
        float tw = ext.width / scale;
        inset = fmaxf(4, (b.w - tw) / 2);
        width = fmaxf(b.w - inset - 2, tw + 2);
    }
    label(s, text, b.x + inset, b.y + (b.h - 13 * 1.45f) / 2, width, 13,
          primary ? (s->light ? OPAQUE(0xffffff) : OPAQUE(0x172032)) : c.ink);
}

umber_frame studio_frame(struct studio *s, umber *graphics, int w, int h, float display_scale, double now) {
    (void)display_scale;
    (void)now;
    s->count = 0;
    s->text_used = 0;
    memset(s->controls, 0, sizeof(s->controls));
    s->menu_box = (struct control_box){0};

    float scale = fminf(w / (float)PICKER_WIDTH, h / (float)PICKER_HEIGHT);
    float ox = (w - PICKER_WIDTH * scale) / 2, oy = (h - PICKER_HEIGHT * scale) / 2;
    struct chrome c = chrome(s->light);
    const struct item *cur = &s->items[s->selected];

    label(s, "Dictation microphone", 24, 20, 380, 21, c.ink);
    label(s, "Applies to the next recording", 24, 52, 492, 12.5f, c.quiet);

    label(s, "Input source", 24, 84, 200, 13, c.quiet);
    struct control_box trigger = {24, 108, 492, 38};
    s->controls[DROPDOWN] = trigger;
    bool trig_hover = s->hover == DROPDOWN && (!s->pressed || s->pressed == DROPDOWN);
    uint32_t trig_fill = s->open ? c.selected : trig_hover ? c.hover : c.button;
    uint32_t trig_border = s->open ? c.tint :
                           s->focus == DROPDOWN ? c.focus :
                           trig_hover ? c.hover_border : c.border;
    rect(s, UMBER_FILL, trigger.x, trigger.y, trigger.w, trigger.h, 6, trig_fill);
    outline(s, trigger, 6, trig_border);

    const char *trigger_text = fit_text(s, graphics, scale, 13.5f, trigger.w - 46, cur->title);
    label(s, trigger_text, trigger.x + 12, trigger.y + (trigger.h - 13.5f * 1.45f) / 2, trigger.w - 42, 13.5f, c.ink);
    label(s, s->open ? "^" : "v", trigger.x + trigger.w - 24, trigger.y + (trigger.h - 13.5f * 1.45f) / 2, 18, 13.5f,
          c.quiet);

    struct control_box card = {24, 158, 492, 60};
    rect(s, UMBER_FILL, card.x, card.y, card.w, card.h, 6, c.button);
    outline(s, card, 6, c.border);
    rect(s, UMBER_FILL, card.x + 14, card.y + 16, 8, 8, 4, cur->available ? c.ok : c.warn);

    char status_buf[MAX_TEXT];
    if (cur->is_default)
        snprintf(status_buf, sizeof(status_buf), "%s", cur->subtitle);
    else if (cur->available)
        snprintf(status_buf, sizeof(status_buf), "Ready · %s", cur->title);
    else
        snprintf(status_buf, sizeof(status_buf), "Unavailable · device not connected");
    const char *status_line = fit_text(s, graphics, scale, 12.5f, card.w - 44, status_buf);
    label(s, status_line, card.x + 30, card.y + 10, card.w - 40, 12.5f, c.ink);

    char device_buf[MAX_TEXT];
    if (cur->is_default)
        snprintf(device_buf, sizeof(device_buf), "Device: @DEFAULT_SOURCE@");
    else
        snprintf(device_buf, sizeof(device_buf), "Device: %s", cur->name);
    const char *device_line = fit_text(s, graphics, scale, 11.5f, card.w - 28, device_buf);
    label(s, device_line, card.x + 14, card.y + 34, card.w - 24, 11.5f, c.quiet);

    const char *hint = fit_text(s, graphics, scale, 11.5f, 492, s->config_hint);
    label(s, hint, 24, 232, 492, 11.5f, c.quiet);

    rect(s, UMBER_FILL, 24, 314, 492, 1, 0, c.border);
    button(s, graphics, scale, c, USE_DEFAULT, "Use default", (struct control_box){24, 326, 112, 30}, false);
    button(s, graphics, scale, c, CANCEL, "Cancel", (struct control_box){342, 326, 82, 30}, false);
    button(s, graphics, scale, c, SAVE, "Save", (struct control_box){434, 326, 82, 30}, true);

    if (s->open) {
        int visible = s->item_count < MAX_VISIBLE ? s->item_count : MAX_VISIBLE;
        float row_h = 38.f;
        float menu_h = visible * row_h + 8.f;
        struct control_box menu = {24, 150, 492, menu_h};
        s->menu_box = menu;
        umber_command *shadow = rect(s, UMBER_SHADOW, menu.x, menu.y + 4, menu.w, menu.h, 7,
                                     s->light ? 0x26000000 : 0x55000000);
        shadow->p[0] = 10.f;
        rect(s, UMBER_FILL, menu.x, menu.y, menu.w, menu.h, 7, c.menu_bg);
        outline(s, menu, 7, c.hover_border);

        bool scrollable = s->item_count > MAX_VISIBLE;
        float row_w = menu.w - (scrollable ? 18.f : 8.f);
        for (int i = 0; i < visible; i++) {
            int idx = s->scroll + i;
            const struct item *it = &s->items[idx];
            enum control cid = ITEM_FIRST + i;
            struct control_box rb = {menu.x + 4, menu.y + 4 + i * row_h, row_w, row_h};
            s->controls[cid] = rb;
            bool is_sel = idx == s->selected;
            bool is_hov = s->hover == cid;
            if (is_sel || is_hov)
                rect(s, UMBER_FILL, rb.x, rb.y, rb.w, rb.h, 5, is_sel ? c.selected : c.hover);
            if (is_sel)
                rect(s, UMBER_FILL, rb.x + 4, rb.y + 8, 3, rb.h - 16, 1.5f, c.tint);
            const char *t1 = fit_text(s, graphics, scale, 12.5f, rb.w - 24, it->title);
            const char *t2 = fit_text(s, graphics, scale, 10.5f, rb.w - 24, it->subtitle);
            label(s, t1, rb.x + 14, rb.y + 3, rb.w - 18, 12.5f, c.ink);
            label(s, t2, rb.x + 14, rb.y + 20, rb.w - 18, 10.5f, it->available ? c.quiet : c.warn);
        }
        if (scrollable) {
            float track_h = menu.h - 12.f;
            float thumb_h = fmaxf(20.f, track_h * ((float)MAX_VISIBLE / (float)s->item_count));
            float max_scroll = (float)(s->item_count - MAX_VISIBLE);
            float thumb_y = menu.y + 6.f + (track_h - thumb_h) * ((float)s->scroll / max_scroll);
            rect(s, UMBER_FILL, menu.x + menu.w - 9, thumb_y, 4, thumb_h, 2, c.hover_border);
        }
    }

    for (uint32_t i = 0; i < s->count; i++) {
        umber_command *cmd = &s->commands[i];
        cmd->x = cmd->x * scale + ox;
        cmd->y = cmd->y * scale + oy;
        cmd->w *= scale;
        cmd->h *= scale;
        for (int corner = 0; corner < 4; corner++)
            cmd->radii[corner] *= scale;
        if (cmd->kind == UMBER_TEXT || cmd->kind == UMBER_SHADOW || cmd->kind == UMBER_BORDER)
            cmd->p[0] *= scale;
    }
    return (umber_frame){.commands = s->commands, .count = s->count, .clear = c.background};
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
        snprintf(why, capacity, "Cannot find a font for microphone picker");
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
        umber_frame frame = studio_frame(s, graphics, width, height, display_scale, 0);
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
        fprintf(stderr, "Microphone picker: %s\n", why);
    }
    umber_target_close(target);
    umber_close(graphics);
    umber_backend_close(backend);
    return result;
}

static struct json_object *member(struct json_object *object, const char *name) {
    struct json_object *value = NULL;
    if (object)
        json_object_object_get_ex(object, name, &value);
    return value;
}

static const char *jstr(struct json_object *object, const char *name, const char *fallback) {
    struct json_object *value = member(object, name);
    return json_object_is_type(value, json_type_string) ? json_object_get_string(value) : fallback;
}

static void populate(struct studio *s, struct json_object *options) {
    const char *configured = jstr(options, "configured", NULL);
    const char *def_name = jstr(options, "default_source", NULL);
    const char *config_path = jstr(options, "config_path", NULL);
    if (config_path && *config_path)
        snprintf(s->config_hint, sizeof(s->config_hint), "Config: %s", config_path);
    else
        snprintf(s->config_hint, sizeof(s->config_hint), "Saves to config.toml");

    const char *def_desc = NULL;
    struct json_object *sources = member(options, "sources");
    if (json_object_is_type(sources, json_type_array)) {
        size_t n = json_object_array_length(sources);
        for (size_t i = 0; i < n; i++) {
            struct json_object *entry = json_object_array_get_idx(sources, i);
            const char *name = jstr(entry, "name", NULL);
            if (name && def_name && strcmp(name, def_name) == 0) {
                def_desc = jstr(entry, "description", name);
                break;
            }
        }
    }

    struct item *first = &s->items[s->item_count++];
    first->is_default = true;
    first->available = true;
    snprintf(first->title, sizeof(first->title), "System default");
    if (def_desc && *def_desc)
        snprintf(first->subtitle, sizeof(first->subtitle), "Follows system default · %s", def_desc);
    else
        snprintf(first->subtitle, sizeof(first->subtitle), "Follows the current system default input");

    bool found_configured = configured == NULL;
    if (json_object_is_type(sources, json_type_array)) {
        size_t n = json_object_array_length(sources);
        for (size_t i = 0; i < n && s->item_count < MAX_ITEMS - 1; i++) {
            struct json_object *entry = json_object_array_get_idx(sources, i);
            const char *name = jstr(entry, "name", NULL);
            if (!name || !*name)
                continue;
            const char *desc = jstr(entry, "description", name);
            bool is_def = json_object_get_boolean(member(entry, "is_default"));
            struct item *it = &s->items[s->item_count];
            it->is_default = false;
            it->available = true;
            snprintf(it->name, sizeof(it->name), "%s", name);
            snprintf(it->title, sizeof(it->title), "%s", desc);
            if (is_def)
                snprintf(it->subtitle, sizeof(it->subtitle), "%s · system default", name);
            else
                snprintf(it->subtitle, sizeof(it->subtitle), "%s", name);
            if (configured && strcmp(name, configured) == 0) {
                s->selected = s->item_count;
                found_configured = true;
            }
            s->item_count++;
        }
    }

    if (configured && !found_configured && s->item_count < MAX_ITEMS) {
        struct item *it = &s->items[s->item_count];
        it->is_default = false;
        it->available = false;
        snprintf(it->name, sizeof(it->name), "%s", configured);
        snprintf(it->title, sizeof(it->title), "%s (unavailable)", configured);
        snprintf(it->subtitle, sizeof(it->subtitle), "%s · not currently connected", configured);
        s->selected = s->item_count;
        s->item_count++;
    }
    reveal_selected(s);
}

int main(int argc, char **argv) {
    struct studio s = {.running = true, .focus = DROPDOWN};
    struct json_object *options = NULL;
    const char *output = NULL, *scheme = NULL;
    int width = PICKER_WIDTH, height = PICKER_HEIGHT;
    float display_scale = 1.f;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--open") == 0) {
            s.open = true;
            continue;
        }
        if (i + 1 == argc)
            goto usage;
        if (strcmp(argv[i], "--offscreen-ppm") == 0)
            output = argv[++i];
        else if (strcmp(argv[i], "--scheme") == 0) {
            scheme = argv[++i];
            if (strcmp(scheme, "dark") != 0 && strcmp(scheme, "light") != 0)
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
        } else {
            goto usage;
        }
    }

    const char *portal = jstr(options, "portal_scheme", "");
    s.light = scheme ? strcmp(scheme, "light") == 0 : strcmp(portal, "light") == 0;
    populate(&s, options);
    int result = output ? offscreen(&s, output, width, height, display_scale) : studio_window(&s);
    json_object_put(options);
    return result;

usage:
    fprintf(stderr, "Usage: depose-mic-picker [--options JSON] [--offscreen-ppm PATH] [--scheme dark|light] [--open] [--size WxH] [--scale S]\n");
    json_object_put(options);
    return 2;
}
