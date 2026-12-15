#include "teach_host.h"
#include "teach_edit.h"

#include <gishur.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

enum {
    HEADER = 60,
    GUTTER = 24,
    GAP = 8,
    MAX_CONTROLS = 2048,
    MAX_COLUMNS = 32,
    MAX_COMMANDS = 8192,
};

typedef enum kind { LABEL, BUTTON, INPUT, AREA, SOURCE } kind;

typedef struct control {
    kind type;
    const char *id;
    json_object *data;
    teach_edit *edit;
    int64_t changed;
    bool disabled;
    bool fixed;
    umber_rect box;
    umber_rect pixels;
    char *caption;
} control;

typedef struct view {
    json_object *message;
    control *items;
    size_t count;
    int64_t epoch;
    int64_t ack;
    float bottom;
    float max_scroll;
} view;

typedef struct palette {
    uint32_t panel, ink, dim, line, well, hover, accent, contrast, wash, success, error;
} palette;

#define RGB(hex) (UINT32_C(0xff000000) | (((hex) & 255U) << 16) | ((hex) & 0xff00U) | ((hex) >> 16))

static const palette light = {
    .panel = RGB(0xf4f5f8),
    .ink = RGB(0x172032),
    .dim = RGB(0x4c5970),
    .line = RGB(0xc8d0de),
    .well = RGB(0xffffff),
    .hover = RGB(0xe9edf4),
    .accent = RGB(0x285793),
    .contrast = RGB(0xffffff),
    .wash = RGB(0xd5e3f6),
    .success = RGB(0x18724a),
    .error = RGB(0xaa2942),
};

static const palette dark = {
    .panel = RGB(0x151a24),
    .ink = RGB(0xebf0fb),
    .dim = RGB(0xb0bdd3),
    .line = RGB(0x414b61),
    .well = RGB(0x1c2331),
    .hover = RGB(0x2a3448),
    .accent = RGB(0x9bbff6),
    .contrast = RGB(0x172032),
    .wash = RGB(0x303f57),
    .success = RGB(0x88e0b3),
    .error = RGB(0xffa0a3),
};

struct teach_host {
    SDL_Window *window;
    SDL_Cursor *pointer;
    SDL_Cursor *text;
    umber *graphics;
    view screen;
    control *focus;
    control *hover;
    control *pressed;
    bool composing;
    int64_t seq;
    float scroll;
    float sx, sy, scale;
    float mouse_sx, mouse_sy;
    umber_command commands[MAX_COMMANDS];
    uint32_t count;
    int32_t clips[(MAX_CONTROLS + 2) * 4];
    uint16_t clip_count;
};

static const char *string(json_object *item, const char *key) {
    json_object *value = json_object_object_get(item, key);
    return json_object_is_type(value, json_type_string) ? json_object_get_string(value) : "";
}

static void release_view(view *screen) {
    for (size_t i = 0; i < screen->count; ++i) {
        control *c = &screen->items[i];
        if (c->edit) {
            te_free(c->edit);
        }
        free(c->caption);
    }
    free(screen->items);
    json_object_put(screen->message);
    *screen = (view){0};
}

static bool enabled(const control *c) {
    return c && !c->disabled && c->type != LABEL;
}

static control *find(view *screen, const char *id) {
    for (size_t i = 0; i < screen->count; ++i) {
        control *c = &screen->items[i];
        if (c->type != LABEL && !strcmp(c->id, id)) {
            return c;
        }
    }
    return NULL;
}

static bool add_row(view *screen, json_object *row, float *y, bool footer) {
    if (!json_object_is_type(row, json_type_array)) {
        return false;
    }
    size_t n = json_object_array_length(row);
    if (!n) {
        return true;
    }
    if (n > MAX_COLUMNS || n > MAX_CONTROLS - screen->count) {
        return false;
    }
    gishur_track_spec tracks[MAX_COLUMNS] = {0};
    float widths[MAX_COLUMNS];
    float height = 0;
    for (size_t i = 0; i < n; ++i) {
        json_object *item = json_object_array_get_idx(row, i);
        if (!json_object_is_type(item, json_type_object)) {
            return false;
        }
        int w = json_object_get_int(json_object_object_get(item, "width"));
        int h = json_object_get_int(json_object_object_get(item, "height"));
        if (w < 0 || w > TEACH_WIDTH || h < 0 || h > TEACH_HEIGHT) {
            return false;
        }
        tracks[i] = (gishur_track_spec){
            .kind = w ? GISHUR_TRACK_FIXED : GISHUR_TRACK_GROW,
            .min_size = w,
            .preferred_size = w,
            .max_size = w ? w : TEACH_WIDTH,
            .weight = w ? 0 : 1,
            .flags = GISHUR_TRACK_VISIBLE,
        };
        height = fmaxf(height, h);
    }
    if (!height) {
        height = 34;
    }
    if (footer) {
        *y = TEACH_HEIGHT - height - 13;
        screen->bottom = *y - 13;
        if (screen->bottom < HEADER + 34) {
            return false;
        }
    }
    if (gishur_tracks_solve_weighted(tracks, (uint32_t)n, TEACH_WIDTH - 2 * GUTTER, GAP, widths) != GISHUR_OK) {
        return false;
    }

    float x = GUTTER;
    for (size_t i = 0; i < n; ++i) {
        json_object *item = json_object_array_get_idx(row, i);
        const char *type = string(item, "kind");
        const char *id = string(item, "id");
        control *c = &screen->items[screen->count++];
        c->id = id;
        c->data = item;
        c->fixed = footer;
        c->disabled = json_object_get_boolean(json_object_object_get(item, "disabled"));
        c->box = (umber_rect){x, *y, widths[i], height};
        x += widths[i] + GAP;
        if (!strcmp(type, "label")) {
            c->type = LABEL;
        } else if (!strcmp(type, "button")) {
            c->type = BUTTON;
        } else if (!strcmp(type, "input")) {
            c->type = INPUT;
        } else if (!strcmp(type, "area")) {
            c->type = AREA;
        } else if (!strcmp(type, "source")) {
            c->type = SOURCE;
        } else {
            return false;
        }
        if (c->type != LABEL && !*id) {
            return false;
        }
    }
    *y += height + GAP;
    return true;
}

static bool parse_view(view *screen, json_object *message) {
    json_object *body = json_object_object_get(message, "body");
    json_object *footer = json_object_object_get(message, "footer");
    if (!json_object_is_type(body, json_type_array) || json_object_array_length(body) > MAX_CONTROLS) {
        return false;
    }
    screen->items = calloc(MAX_CONTROLS, sizeof(*screen->items));
    if (!screen->items) {
        return false;
    }
    screen->message = json_object_get(message);
    screen->epoch = json_object_get_int64(json_object_object_get(message, "epoch"));
    screen->ack = json_object_get_int64(json_object_object_get(message, "ack"));
    screen->bottom = TEACH_HEIGHT - 60;
    float y = HEADER + 14;
    for (size_t i = 0; i < json_object_array_length(body); ++i) {
        if (!add_row(screen, json_object_array_get_idx(body, i), &y, false)) {
            return false;
        }
    }
    float footer_y = 0;
    if (footer && !add_row(screen, footer, &footer_y, true)) {
        return false;
    }
    screen->max_scroll = fmaxf(0, y + 6 - screen->bottom);
    return true;
}

static void scroll_to(teach_host *host, float value) {
    host->scroll = fmaxf(0, fminf(value, host->screen.max_scroll));
}

static void focus(teach_host *host, control *next, bool reveal) {
    if (!enabled(next)) {
        next = NULL;
    }
    if (next != host->focus) {
        if (host->focus && host->focus->edit) {
            te_focus(host->focus->edit, false);
        }
        if (host->window && SDL_TextInputActive(host->window)) {
            SDL_StopTextInput(host->window);
        }
        host->composing = false;
        host->focus = next;
        if (next && next->edit) {
            te_focus(next->edit, true);
            if (host->window && next->type != SOURCE) {
                SDL_StartTextInput(host->window);
            }
        }
    }
    if (next && reveal && !next->fixed) {
        float bottom = next->box.y + next->box.h + 6 - host->screen.bottom;
        float top = next->box.y - HEADER - 6;
        scroll_to(host, fminf(top, fmaxf(bottom, host->scroll)));
    }
}

static void release_pointer(teach_host *host) {
    if (host->window && host->pressed) {
        SDL_CaptureMouse(false);
    }
    host->pressed = NULL;
}

void teach_host_hide(teach_host *host) {
    focus(host, NULL, false);
    release_pointer(host);
    host->hover = NULL;
    host->scroll = 0;
    release_view(&host->screen);
}

static control *retained(view *screen, control *old) {
    control *c = old ? find(screen, old->id) : NULL;
    return enabled(c) && c->type == old->type ? c : NULL;
}

bool teach_host_update(teach_host *host, json_object *message) {
    view screen = {0};
    if (!parse_view(&screen, message)) {
        release_view(&screen);
        return false;
    }
    bool same = host->screen.message && host->screen.epoch == screen.epoch;
    if (same && screen.ack < host->screen.ack) {
        release_view(&screen);
        return true;
    }
    if (!same) {
        teach_host_hide(host);
    }
    control *next = retained(&screen, host->focus);
    if (!next) {
        focus(host, NULL, false);
    }
    for (size_t i = 0; i < screen.count; ++i) {
        control *c = &screen.items[i];
        if (c->type == BUTTON || c->type == LABEL) {
            continue;
        }
        control *old = find(&host->screen, c->id);
        if (old && old->type == c->type && old->edit) {
            c->edit = old->edit;
            c->changed = old->changed;
            old->edit = NULL;
        } else {
            c->edit = te_new(c->type != INPUT, c->type == SOURCE);
        }
        const char *text = string(c->data, "text");
        if (!c->edit || (c->changed <= screen.ack && strcmp(te_text(c->edit), text) && !te_set(c->edit, text))) {
            release_view(&screen);
            return false;
        }
    }
    host->focus = next;
    host->hover = retained(&screen, host->hover);
    control *held = retained(&screen, host->pressed);
    if (!held) {
        release_pointer(host);
    }
    host->pressed = held;
    release_view(&host->screen);
    host->screen = screen;
    scroll_to(host, host->scroll);
    const char *request = string(message, "focus");
    if (*request) {
        focus(host, find(&host->screen, request), true);
    }
    return true;
}

static umber_rect pixels(teach_host *host, umber_rect box) {
    return umber_snap_rect(box.x, box.y, box.w, box.h, host->sx, host->sy);
}

static bool shape(teach_host *host, umber_rect r, float radius, float border, uint32_t colour, uint16_t clip) {
    if (host->count == MAX_COMMANDS) {
        return false;
    }
    float rad = radius * host->scale;
    host->commands[host->count++] = (umber_command){
        .kind = border ? UMBER_BORDER : UMBER_FILL,
        .x = r.x,
        .y = r.y,
        .w = r.w,
        .h = r.h,
        .radii = {rad, rad, rad, rad},
        .p = {border * host->scale},
        .colour = colour,
        .clip = clip,
    };
    return true;
}

static bool caption(teach_host *host, umber_rect r, const char *text, float size, int weight, uint32_t colour,
                    bool centered, uint16_t clip, char **storage) {
    if (!*text) {
        return true;
    }
    if (host->count == MAX_COMMANDS) {
        return false;
    }
    size *= host->scale;
    uint32_t len = (uint32_t)strlen(text);
    umber_extent ext = umber_measure(host->graphics, text, len, size, weight, 0, 0, NULL, 0);
    if (storage && ext.width > r.w) {
        char *fit = realloc(*storage, len + 4);
        if (!fit) {
            return false;
        }
        *storage = fit;
        if (umber_ellipsize(host->graphics, text, len, size, weight, 0, r.w, UMBER_ELLIPSIZE_END, fit, len + 4, &ext)) {
            text = fit;
            len = (uint32_t)strlen(text);
        }
    }
    host->commands[host->count++] = (umber_command){
        .kind = UMBER_TEXT,
        .x = roundf(r.x + (centered ? (r.w - ext.width) / 2 : 0)),
        .y = roundf(r.y + (r.h - ext.line) / 2),
        .w = r.w,
        .h = ext.line,
        .colour = colour,
        .p = {size, weight},
        .text = text,
        .length = len,
        .clip = clip,
    };
    return true;
}

static umber_rect close_box(teach_host *host) {
    return pixels(host, (umber_rect){TEACH_WIDTH - 50, 13, 34, 34});
}

static bool chrome(teach_host *host, palette p) {
    const float heights[] = {7, 16, 24, 12, 6};
    for (size_t i = 0; i < sizeof heights / sizeof heights[0]; ++i) {
        umber_rect bar = {GUTTER + 1 + i * 5, (HEADER - heights[i]) / 2, 2.5f, heights[i]};
        if (!shape(host, pixels(host, bar), 1.25f, 0, p.accent, 0)) {
            return false;
        }
    }
    const char *title = string(host->screen.message, "title");
    umber_rect title_box = pixels(host, (umber_rect){GUTTER + 35, 0, 470, HEADER});
    return caption(host, title_box, *title ? title : "Dictation dictionary", 19, 650, p.ink, false, 0, NULL) &&
           caption(host, close_box(host), "×", 22, 400, p.dim, true, 0, NULL) &&
           shape(host, pixels(host, (umber_rect){0, HEADER - 1, TEACH_WIDTH, 1}), 0, 0, p.line, 0) &&
           shape(host, pixels(host, (umber_rect){0, host->screen.bottom, TEACH_WIDTH, 1}), 0, 0, p.line, 0);
}

static bool draw_control(teach_host *host, control *c, palette p) {
    const char *style = string(c->data, "style");
    bool primary = !strcmp(style, "primary");
    bool quiet = !strcmp(style, "quiet");
    bool active = !strcmp(style, "active");
    bool title = !strcmp(style, "title");
    bool focused = c == host->focus;
    bool button = c->type == BUTTON;
    bool hover = c == host->hover && (!host->pressed || host->pressed == c);
    uint16_t clip = c->fixed ? 0 : 1;
    umber_rect r = c->pixels;
    uint32_t ink = p.ink;
    if (!strcmp(style, "success")) {
        ink = p.success;
    } else if (!strcmp(style, "error")) {
        ink = p.error;
    } else if (!strcmp(style, "accent") || active) {
        ink = p.accent;
    } else if (quiet) {
        ink = button ? p.accent : p.dim;
    }
    if (button || c->edit) {
        uint32_t fill = primary ? p.accent : active ? p.wash : p.well;
        if (c->disabled) {
            fill = p.hover;
        } else if (button && hover) {
            fill = primary ? p.accent : host->pressed ? p.wash : p.hover;
        }
        if (c->type != SOURCE && (!quiet || hover) && !shape(host, r, 7, 0, fill, clip)) {
            return false;
        }
        if (primary) {
            ink = p.contrast;
        }
        if (!quiet && !primary && !active && c->type != SOURCE && !shape(host, r, 7, 1, p.line, clip)) {
            return false;
        }
        if (focused) {
            float gap = (button ? 3 : 1) * host->scale;
            umber_rect ring = {r.x - gap, r.y - gap, r.w + 2 * gap, r.h + 2 * gap};
            if (!shape(host, ring, 8, 2, p.accent, clip)) {
                return false;
            }
        }
    }
    if (c->disabled) {
        ink = p.dim;
    }

    float top = c->fixed ? r.y : fmaxf(r.y, host->clips[1]);
    float bottom = c->fixed ? r.y + r.h : fminf(r.y + r.h, host->clips[1] + host->clips[3]);
    if (bottom <= top) {
        return true;
    }
    int32_t *bounds = host->clips + 4 * host->clip_count++;
    bounds[0] = (int32_t)r.x;
    bounds[1] = (int32_t)top;
    bounds[2] = (int32_t)r.w;
    bounds[3] = (int32_t)(bottom - top);
    if (c->edit) {
        te_layout(c->edit, host->graphics, r.x, r.y, r.w, r.h, host->scale);
        size_t available = MAX_COMMANDS - host->count;
        size_t n = te_draw(c->edit, host->commands + host->count, available, ink, p.wash, p.accent,
                           string(c->data, "placeholder"), string(c->data, "highlight"));
        if (n >= available) {
            return false;
        }
        for (size_t i = 0; i < n; ++i) {
            host->commands[host->count++].clip = host->clip_count;
        }
        if (focused && host->window && c->type != SOURCE) {
            SDL_Rect area = {(int)(r.x / host->mouse_sx), (int)(r.y / host->mouse_sy), (int)(r.w / host->mouse_sx),
                             (int)(r.h / host->mouse_sy)};
            SDL_SetTextInputArea(host->window, &area, 0);
        }
        return true;
    }
    float size = title ? 19 : button ? 13 : quiet ? 12.5f : 14;
    int weight = title || active || primary ? 650 : quiet ? 400 : 500;
    if (button) {
        r.x += 6 * host->scale;
        r.w = fmaxf(0, r.w - 12 * host->scale);
    }
    return caption(host, r, string(c->data, "text"), size, weight, ink, button, host->clip_count, &c->caption);
}

bool teach_host_draw(teach_host *host, int width, int height, umber_frame *out) {
    host->count = 0;
    host->clip_count = 1;
    host->sx = (float)width / TEACH_WIDTH;
    host->sy = (float)height / TEACH_HEIGHT;
    host->scale = fminf(host->sx, host->sy);
    int w = TEACH_WIDTH;
    int h = TEACH_HEIGHT;
    if (host->window && !SDL_GetWindowSize(host->window, &w, &h)) {
        return false;
    }
    host->mouse_sx = (float)width / w;
    host->mouse_sy = (float)height / h;
    palette p = json_object_get_boolean(json_object_object_get(host->screen.message, "light")) ? light : dark;
    umber_snap_clip(0, HEADER, TEACH_WIDTH, host->screen.bottom - HEADER, host->sx, host->sy, host->clips);
    if (!chrome(host, p)) {
        return false;
    }
    for (size_t i = 0; i < host->screen.count; ++i) {
        control *c = &host->screen.items[i];
        umber_rect box = c->box;
        if (!c->fixed) {
            box.y -= host->scroll;
        }
        c->pixels = pixels(host, box);
        if (!c->fixed && (box.y >= host->screen.bottom || box.y + box.h <= HEADER)) {
            continue;
        }
        if (!draw_control(host, c, p)) {
            return false;
        }
    }
    if (host->screen.max_scroll > 0) {
        float track = host->screen.bottom - HEADER - 10;
        float thumb = fmaxf(24, track * track / (track + host->screen.max_scroll));
        float y = HEADER + 5 + (track - thumb) * host->scroll / host->screen.max_scroll;
        if (!shape(host, pixels(host, (umber_rect){TEACH_WIDTH - 9, y, 4, thumb}), 2, 0, p.dim, 1)) {
            return false;
        }
    }
    *out = (umber_frame){
        .commands = host->commands,
        .count = host->count,
        .clips = host->clips,
        .clip_count = host->clip_count,
        .clear = p.panel,
    };
    return true;
}

static json_object *action(teach_host *host, const char *id, const char *name, const char *value) {
    json_object *message = json_object_new_object();
    json_object_object_add(message, "epoch", json_object_new_int64(host->screen.epoch));
    json_object_object_add(message, "seq", json_object_new_int64(++host->seq));
    json_object_object_add(message, "id", json_object_new_string(id));
    json_object_object_add(message, "action", json_object_new_string(name));
    if (value) {
        json_object_object_add(message, "value", json_object_new_string(value));
    }
    return message;
}

static void tab(teach_host *host, bool back) {
    size_t n = host->screen.count;
    size_t i = host->focus ? (size_t)(host->focus - host->screen.items) : back ? 0 : n - 1;
    for (size_t step = 0; step < n; ++step) {
        i = (i + (back ? n - 1 : 1)) % n;
        control *c = &host->screen.items[i];
        if (enabled(c)) {
            focus(host, c, true);
            break;
        }
    }
}

static control *hit(teach_host *host, float x, float y) {
    bool body = y >= host->clips[1] && y < host->clips[1] + host->clips[3];
    for (size_t i = 0; i < host->screen.count; ++i) {
        control *c = &host->screen.items[i];
        if ((body || c->fixed) && enabled(c) && umber_rect_contains_pixel(c->pixels, x, y)) {
            return c;
        }
    }
    return NULL;
}

static json_object *edit_event(teach_host *host, control *c, const SDL_Event *event, float x, float y, bool *dirty) {
    if (!c || !c->edit) {
        return NULL;
    }
    int flags = te_event(c->edit, event, x, y);
    if (flags & TE_HANDLED) {
        *dirty = true;
    }
    if (flags & TE_CHANGED) {
        focus(host, c, true);
        json_object *message = action(host, c->id, "input", te_text(c->edit));
        c->changed = host->seq;
        if (c->type == AREA && event->type == SDL_EVENT_KEY_DOWN && event->key.key == SDLK_V &&
            (event->key.mod & SDL_KMOD_CTRL)) {
            json_object_object_add(message, "paste", json_object_new_boolean(true));
        }
        return message;
    }
    if (flags & TE_SELECTED) {
        char *text = te_selection(c->edit);
        json_object *message = text ? action(host, c->id, "select", text) : NULL;
        free(text);
        return message;
    }
    return NULL;
}

static json_object *pointer_event(teach_host *host, const SDL_Event *event, bool *dirty) {
    bool motion = event->type == SDL_EVENT_MOUSE_MOTION;
    if (!motion && event->button.button != SDL_BUTTON_LEFT) {
        return NULL;
    }
    float x = (motion ? event->motion.x : event->button.x) * host->mouse_sx;
    float y = (motion ? event->motion.y : event->button.y) * host->mouse_sy;
    control *c = hit(host, x, y);
    bool close = umber_rect_contains_pixel(close_box(host), x, y);
    if (motion) {
        if (host->hover != c) {
            *dirty = true;
            host->hover = c;
        }
        if (host->window) {
            SDL_SetCursor(c && c->edit ? host->text : c || close ? host->pointer : SDL_GetDefaultCursor());
        }
        return edit_event(host, host->pressed, event, x, y, dirty);
    }
    *dirty = true;
    if (event->type == SDL_EVENT_MOUSE_BUTTON_DOWN) {
        if (close) {
            return action(host, "cancel", "click", NULL);
        }
        focus(host, c, false);
        host->pressed = c;
        if (c && host->window) {
            SDL_CaptureMouse(true);
        }
        return edit_event(host, c, event, x, y, dirty);
    }
    control *held = host->pressed;
    release_pointer(host);
    if (held && held == c && c->type == BUTTON) {
        return action(host, c->id, "click", NULL);
    }
    return edit_event(host, held, event, x, y, dirty);
}

json_object *teach_host_event(teach_host *host, const SDL_Event *event, bool *dirty) {
    control *c = host->focus;
    switch (event->type) {
    case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
    case SDL_EVENT_QUIT:
        return action(host, "cancel", "click", NULL);
    case SDL_EVENT_WINDOW_FOCUS_LOST:
        release_pointer(host);
        host->composing = false;
        if (c && c->edit) {
            te_focus(c->edit, false);
        }
        *dirty = true;
        break;
    case SDL_EVENT_WINDOW_FOCUS_GAINED:
        if (c && c->edit) {
            te_focus(c->edit, true);
        }
        *dirty = true;
        break;
    case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
    case SDL_EVENT_WINDOW_EXPOSED:
    case SDL_EVENT_WINDOW_RESTORED:
        *dirty = true;
        break;
    case SDL_EVENT_WINDOW_MOUSE_LEAVE:
        host->hover = NULL;
        *dirty = true;
        break;
    case SDL_EVENT_MOUSE_BUTTON_DOWN:
    case SDL_EVENT_MOUSE_BUTTON_UP:
    case SDL_EVENT_MOUSE_MOTION:
        return pointer_event(host, event, dirty);
    case SDL_EVENT_MOUSE_WHEEL: {
        float x = event->wheel.mouse_x * host->mouse_sx;
        float y = event->wheel.mouse_y * host->mouse_sy;
        control *over = hit(host, x, y);
        if (!over || !over->edit || !(te_event(over->edit, event, x, y) & TE_HANDLED)) {
            float dy = event->wheel.y * (event->wheel.direction == SDL_MOUSEWHEEL_FLIPPED ? -1 : 1);
            scroll_to(host, host->scroll - dy * 42);
        }
        *dirty = true;
        break;
    }
    case SDL_EVENT_TEXT_EDITING:
    case SDL_EVENT_TEXT_INPUT:
        host->composing = event->type == SDL_EVENT_TEXT_EDITING && event->edit.text && *event->edit.text;
        return edit_event(host, c, event, 0, 0, dirty);
    case SDL_EVENT_KEY_DOWN: {
        SDL_Keycode key = event->key.key;
        bool enter = key == SDLK_RETURN || key == SDLK_KP_ENTER;
        if (host->composing) {
            return NULL;
        }
        bool arrow = (key == SDLK_UP || key == SDLK_DOWN) && (!c || c->type == BUTTON) &&
                     json_object_get_boolean(json_object_object_get(host->screen.message, "arrow_navigation"));
        if (key == SDLK_TAB || arrow) {
            tab(host, arrow ? key == SDLK_UP : (event->key.mod & SDL_KMOD_SHIFT) != 0);
            *dirty = true;
        } else if (key == SDLK_ESCAPE && !event->key.repeat) {
            return action(host, "cancel", "click", NULL);
        } else if (key == SDLK_PAGEDOWN || key == SDLK_PAGEUP) {
            float page = host->screen.bottom - HEADER - 42;
            scroll_to(host, host->scroll + (key == SDLK_PAGEUP ? -page : page));
            *dirty = true;
        } else if (c && c->type == BUTTON && (enter || key == SDLK_SPACE) && !event->key.repeat) {
            return action(host, c->id, "click", NULL);
        } else if (c && c->type == INPUT && enter && !event->key.repeat) {
            return action(host, c->id, "enter", NULL);
        } else {
            return edit_event(host, c, event, 0, 0, dirty);
        }
        break;
    }
    }
    return NULL;
}

static SDL_HitTestResult SDLCALL drag_title(SDL_Window *window, const SDL_Point *point, void *data) {
    (void)window;
    teach_host *host = data;
    float y = point->y * host->mouse_sy;
    float x = point->x * host->mouse_sx;
    return y < HEADER * host->sy && !umber_rect_contains_pixel(close_box(host), x, y) ? SDL_HITTEST_DRAGGABLE
                                                                                      : SDL_HITTEST_NORMAL;
}

teach_host *teach_host_open(SDL_Window *window, umber *graphics) {
    teach_host *host = calloc(1, sizeof(*host));
    if (host) {
        host->graphics = graphics;
        host->window = window;
        host->screen.bottom = TEACH_HEIGHT - 60;
        if (window) {
            SDL_SetWindowHitTest(window, drag_title, host);
            host->pointer = SDL_CreateSystemCursor(SDL_SYSTEM_CURSOR_POINTER);
            host->text = SDL_CreateSystemCursor(SDL_SYSTEM_CURSOR_TEXT);
        }
    }
    return host;
}

void teach_host_close(teach_host *host) {
    if (!host) {
        return;
    }
    teach_host_hide(host);
    if (host->window) {
        SDL_SetWindowHitTest(host->window, NULL, NULL);
        SDL_DestroyCursor(host->pointer);
        SDL_DestroyCursor(host->text);
    }
    free(host);
}
