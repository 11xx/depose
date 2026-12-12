#include "teach_edit.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <umber-shell/controls.h>

enum { TEXT_LIMIT = 4 * 1024 * 1024, HISTORY = 64 };

typedef struct {
    char *text;
    size_t len, anchor, caret;
} passage;

typedef struct {
    passage entries[HISTORY];
    size_t count, bytes;
} history;

typedef struct {
    uint32_t start, end;
} row;

struct teach_edit {
    /* Umber Shell owns single-line edits and IME state. Its input sanitizer
       flattens line breaks, so passages keep their own document and history. */
    ush_text_input *input;
    bool multi, readonly, dragging, upstream, reveal;
    passage doc;
    history undo, redo;
    uint64_t typed;
    umber *g;
    float x, y, width, height, size, step, goal, last_x, last_y;
    row *rows;
    size_t count, capacity, first, visible, left;
    char *composition;
    size_t pre_start, pre_end, pre_caret;
};

static void discard(history *h) {
    while (h->count) free(h->entries[--h->count].text);
    h->bytes = 0;
}

static void push(history *h, passage p) {
    while (h->count == HISTORY || h->bytes + p.len > 2 * TEXT_LIMIT) {
        h->bytes -= h->entries[0].len;
        free(h->entries[0].text);
        memmove(h->entries, h->entries + 1, --h->count * sizeof(passage));
    }
    h->entries[h->count++] = p;
    h->bytes += p.len;
}

static void invalidate(teach_edit *e) {
    free(e->composition);
    e->composition = NULL;
    e->count = 0;
    e->reveal = true;
    e->upstream = false;
    e->goal = -1;
}

teach_edit *te_new(bool multi, bool readonly) {
    teach_edit *e = calloc(1, sizeof *e);
    if (!e) return NULL;
    e->multi = multi;
    e->readonly = readonly;
    e->goal = -1;
    if (ush_text_input_open(&e->input) != USH_OK || (multi && !(e->doc.text = calloc(1, 1)))) {
        te_free(e);
        return NULL;
    }
    return e;
}

void te_free(teach_edit *e) {
    if (!e) return;
    ush_text_input_close(e->input);
    discard(&e->undo);
    discard(&e->redo);
    free(e->doc.text);
    free(e->composition);
    free(e->rows);
    free(e);
}

const char *te_text(teach_edit *e) {
    return e->multi ? e->doc.text : ush_text_input_text(e->input).data;
}

static bool valid(const char *text, size_t len) {
    if (len > TEXT_LIMIT) return false;
    while (len) {
        size_t before = len;
        if (SDL_StepUTF8(&text, &len) == SDL_INVALID_UNICODE_CODEPOINT && before - len == 1)
            return false;
    }
    return true;
}

bool te_set(teach_edit *e, const char *text) {
    if (!text || !strcmp(text, te_text(e))) return false;
    size_t len = strlen(text);
    if (!valid(text, len)) return false;
    if (e->multi) {
        char *copy = malloc(len + 1);
        if (!copy) return false;
        memcpy(copy, text, len + 1);
        free(e->doc.text);
        e->doc = (passage){.text = copy, .len = len};
        discard(&e->undo);
        discard(&e->redo);
        ush_text_input_clear_preedit(e->input);
    } else if (ush_text_input_set_text(e->input, text, len) != USH_OK) {
        return false;
    }
    invalidate(e);
    e->typed = e->first = e->left = 0;
    e->dragging = false;
    return true;
}

static void range(teach_edit *e, size_t *start, size_t *end) {
    if (!e->multi) {
        ush_text_input_selection_range(e->input, start, end);
    } else {
        size_t a = e->doc.anchor, b = e->doc.caret;
        *start = a < b ? a : b;
        *end = a < b ? b : a;
    }
}

char *te_selection(teach_edit *e) {
    size_t start, end;
    range(e, &start, &end);
    if (start == end) return NULL;
    char *copy = malloc(end - start + 1);
    if (copy) {
        memcpy(copy, te_text(e) + start, end - start);
        copy[end - start] = '\0';
    }
    return copy;
}

void te_focus(teach_edit *e, bool focused) {
    if (focused == ush_text_input_is_focused(e->input)) return;
    if (!focused) {
        e->dragging = false;
        e->typed = 0;
        if (ush_text_input_preedit(e->input).len) invalidate(e);
    }
    ush_text_input_set_focused(e->input, focused, SDL_GetTicks());
}

static char *splice(const char *text, size_t len, size_t start, size_t end,
                    const char *insert, size_t n) {
    char *s = malloc(len - (end - start) + n + 1);
    if (!s) return NULL;
    memcpy(s, text, start);
    memcpy(s + start, insert, n);
    memcpy(s + start + n, text + end, len - end + 1);
    return s;
}

static int replace(teach_edit *e, size_t start, size_t end, const char *s, size_t n, bool typing) {
    if (start == end && !n) return TE_HANDLED;
    uint64_t now = SDL_GetTicks();
    size_t len = e->multi ? e->doc.len : ush_text_input_text(e->input).len;
    if (!valid(s, n) || len - (end - start) + n > TEXT_LIMIT) return TE_HANDLED;
    if (!e->multi) {
        bool changed = false;
        if (n) ush_text_input_insert_utf8(e->input, s, n, now, 0, NULL, &changed);
        else ush_text_input_cut(e->input, NULL, now, 0, NULL, &changed);
        if (!changed) return TE_HANDLED;
    } else {
        char *next = splice(e->doc.text, len, start, end, s, n);
        if (!next) return TE_HANDLED;
        typing = typing && start == end && umber_grapheme_next(s, n, 0) == n && s[0] != ' ';
        if (typing && e->typed && now - e->typed <= 600) free(e->doc.text);
        else push(&e->undo, e->doc);
        e->typed = typing ? now : 0;
        discard(&e->redo);
        size_t total = len - (end - start) + n, pos = start + n;
        /* Inserting or removing a separator can join two grapheme clusters. */
        size_t edge = umber_grapheme_snap(next, total, pos);
        if (edge < pos) pos = umber_grapheme_next(next, total, edge);
        e->doc = (passage){next, total, pos, pos};
    }
    ush_text_input_clear_preedit(e->input);
    invalidate(e);
    return TE_HANDLED | TE_CHANGED;
}

static const char *display(teach_edit *e) {
    return e->composition ? e->composition : te_text(e);
}

static size_t caret(teach_edit *e) {
    if (e->composition) return e->pre_caret;
    return e->multi ? e->doc.caret : ush_text_input_caret(e->input);
}

static float measure(teach_edit *e, const char *s, size_t len) {
    return umber_measure(e->g, s, (uint32_t)len, e->size, 400, 0, 0, NULL, 0).width;
}

/* Bound shaping work even for an entire paragraph with no whitespace.
   The last fitting grapheme is a fallback for words wider than the field. */
static size_t fit(teach_edit *e, const char *s, size_t n, bool wrap) {
    size_t lo = 0, hi = n;
    for (size_t step = 128; step < n; step *= 2) {
        size_t p = umber_grapheme_snap(s, n, step);
        if (measure(e, s, p) > e->width) {
            hi = p;
            break;
        }
        lo = p;
    }
    if (hi == n && measure(e, s, n) <= e->width) return n;
    while (lo < hi) {
        size_t p = umber_grapheme_snap(s, n, (lo + hi) / 2);
        if (p == lo) p = umber_grapheme_next(s, n, lo);
        if (p >= hi) break;
        if (measure(e, s, p) <= e->width) lo = p;
        else hi = p;
    }
    if (wrap) {
        for (size_t i = lo; i; i--)
            if ((s[i - 1] == ' ' || s[i - 1] == '\t') && umber_grapheme_snap(s, n, i) == i)
                return i;
    }
    return lo;
}

static bool append_row(teach_edit *e, size_t start, size_t end) {
    if (e->count == e->capacity) {
        size_t cap = e->capacity ? e->capacity * 2 : 16;
        row *rows = realloc(e->rows, cap * sizeof *rows);
        if (!rows) {
            e->count = 0;
            return false;
        }
        e->rows = rows;
        e->capacity = cap;
    }
    e->rows[e->count++] = (row){start, end};
    return true;
}

static size_t current_row(teach_edit *e) {
    size_t lo = 0, hi = e->count, pos = caret(e);
    while (hi - lo > 1) {
        size_t mid = (lo + hi) / 2;
        if (e->rows[mid].start <= pos) lo = mid;
        else hi = mid;
    }
    if (e->upstream && lo && e->rows[lo - 1].end == pos) lo--;
    return lo;
}

static bool arrange(teach_edit *e) {
    if (!e->g || e->width <= 0 || !e->visible) return false;
    if (!e->count) {
        const char *text = te_text(e);
        size_t n = e->multi ? e->doc.len : ush_text_input_text(e->input).len;
        ush_text_view pre = ush_text_input_preedit(e->input);
        if (pre.len && !e->composition) {
            size_t end;
            range(e, &e->pre_start, &end);
            e->composition = splice(text, n, e->pre_start, end, pre.data, pre.len);
            if (!e->composition) return false;
            e->pre_end = e->pre_start + pre.len;
            e->pre_caret = e->pre_start + ush_text_input_preedit_cursor_byte(e->input);
        }
        if (e->composition) {
            text = e->composition;
            n = strlen(text);
        }
        if (!e->multi) {
            size_t pos = umber_grapheme_snap(text, n, caret(e));
            size_t start = umber_grapheme_snap(text, n, e->left < pos ? e->left : pos);
            size_t end = start + fit(e, text + start, n - start, false);
            if (end < pos || (start && end == n)) {
                /* Reveal the caret, or backfill newly empty space after deletion. */
                size_t target = end < pos ? pos : n;
                size_t hi = target;
                start = 0;
                for (size_t step = 128; step < target; step *= 2) {
                    size_t p = umber_grapheme_snap(text, n, target - step);
                    if (measure(e, text + p, target - p) > e->width) {
                        start = p;
                        break;
                    }
                    hi = p;
                }
                while (start < hi) {
                    size_t p = umber_grapheme_snap(text, n, (start + hi) / 2);
                    if (measure(e, text + p, target - p) <= e->width) hi = p;
                    else start = umber_grapheme_next(text, n, p);
                }
                end = start + fit(e, text + start, n - start, false);
            }
            e->left = start;
            if (!append_row(e, start, end)) return false;
        } else {
            for (size_t start = 0;;) {
                size_t end = start + strcspn(text + start, "\r\n");
                do {
                    size_t len = fit(e, text + start, end - start, true);
                    if (!len && start < end) len = umber_grapheme_next(text + start, end - start, 0);
                    if (!append_row(e, start, start + len)) return false;
                    start += len;
                } while (start < end);
                if (end == n) break;
                start = end + 1;
                if (text[end] == '\r' && text[start] == '\n') start++;
            }
        }
    }
    if (e->reveal) {
        size_t at = current_row(e);
        if (at < e->first) e->first = at;
        if (at >= e->first + e->visible) e->first = at + 1 - e->visible;
        e->reveal = false;
    }
    if (e->count <= e->visible) e->first = 0;
    else if (e->first > e->count - e->visible) e->first = e->count - e->visible;
    return true;
}

void te_layout(teach_edit *e, umber *g, float x, float y, float w, float h, float scale) {
    float width = w - 20 * scale, size = 15 * scale;
    if (e->g != g || e->width != width || e->size != size || e->height != h) {
        e->count = 0;
        e->reveal = true;
    }
    e->g = g;
    e->width = width;
    e->height = h;
    e->size = size;
    e->step = 20 * scale;
    e->x = x + 10 * scale;
    e->y = y + (e->multi ? fminf(10 * scale, (h - e->step) / 2) : (h - e->step) / 2);
    e->visible = scale > 0 && h >= e->step ? (size_t)fmaxf(1, (h - 20 * scale) / e->step) : 0;
    if (!e->multi && e->visible) e->visible = 1;
    arrange(e);
}

static float caret_x(teach_edit *e, row r) {
    umber_text_caret_rect cr = {0};
    umber_text_caret(e->g, display(e) + r.start, r.end - r.start, e->size, 400, 0,
                     (uint32_t)(caret(e) - r.start), &cr);
    return cr.x;
}

static size_t hit(teach_edit *e, row r, float x) {
    umber_text_hit_result result = {0};
    const char *s = display(e) + r.start;
    umber_text_hit(e->g, s, r.end - r.start, e->size, 400, 0, x, &result);
    return r.start + umber_grapheme_snap(s, r.end - r.start, result.byte_offset);
}

static void move_to(teach_edit *e, size_t pos, bool extend, bool upstream) {
    e->doc.caret = pos;
    if (!extend) e->doc.anchor = pos;
    e->upstream = upstream;
    e->typed = 0;
    e->reveal = true;
}

/* The single-line control's hit callback needs an offset in the full buffer,
   even when only a suffix fits in the viewport. */
static bool single_hit(void *data, const char *text, uint32_t len, float x, umber_text_hit_result *out) {
    teach_edit *e = data;
    row r = e->rows[0];
    size_t pos = hit(e, r, x);
    if (x < 0) pos = umber_grapheme_prev(text, len, r.start);
    if (x > e->width) pos = umber_grapheme_next(text, len, r.end);
    out->byte_offset = (uint32_t)pos;
    return true;
}

static int completed(teach_edit *e) {
    size_t a, b;
    range(e, &a, &b);
    return TE_HANDLED | (e->readonly && a != b ? TE_SELECTED : 0);
}

static int pointer(teach_edit *e, const SDL_Event *ev, float x, float y) {
    bool down = ev->type == SDL_EVENT_MOUSE_BUTTON_DOWN;
    if (!down && !e->dragging) return 0;
    if (ev->type != SDL_EVENT_MOUSE_MOTION && ev->button.button != SDL_BUTTON_LEFT) return 0;
    bool up = ev->type == SDL_EVENT_MOUSE_BUTTON_UP;
    if (up) {
        e->dragging = false;
        if (x == e->last_x && y == e->last_y) {
            if (!e->multi) ush_text_input_mouse_up(e->input);
            return completed(e);
        }
    }
    if (down && ush_text_input_preedit(e->input).len) {
        ush_text_input_clear_preedit(e->input);
        invalidate(e);
    }
    if (!arrange(e)) return 0;
    bool shift = down && (SDL_GetModState() & SDL_KMOD_SHIFT);
    e->last_x = x;
    e->last_y = y;
    e->dragging = !up;
    e->goal = -1;
    if (!e->multi) {
        ush_text_measure_ops ops = {.userdata = e, .hit = single_hit};
        if (down) ush_text_input_mouse_down(e->input, x, 0, shift, SDL_GetTicks(), &ops);
        else ush_text_input_mouse_move(e->input, x, 0, &ops);
        if (up) ush_text_input_mouse_up(e->input);
        invalidate(e);
    } else {
        if (down) y = fmaxf(0, fminf(y, e->step * e->visible - 1));
        int line = (int)e->first + (int)floorf(y / e->step);
        if (line < 0) line = 0;
        if ((size_t)line >= e->count) line = (int)e->count - 1;
        row r = e->rows[line];
        size_t pos = hit(e, r, x);
        move_to(e, pos, !down || shift, pos == r.end && pos != r.start);
        if (down && ev->button.clicks >= 3) {
            e->doc.anchor = r.start;
            e->doc.caret = r.end;
            e->upstream = true;
        } else if (down && ev->button.clicks == 2 && r.end > r.start) {
            if (pos == r.end) pos = umber_grapheme_prev(e->doc.text, e->doc.len, pos);
            umber_word_bounds(e->doc.text, e->doc.len, pos, &e->doc.anchor, &e->doc.caret);
            e->upstream = true;
        }
    }
    return up ? completed(e) : TE_HANDLED;
}

static int passage_key(teach_edit *e, ush_key key, bool ctrl, bool shift, size_t a, size_t b) {
    passage p = e->doc;
    bool back = key == USH_KEY_BACKSPACE || key == USH_KEY_LEFT;
    if (key != USH_KEY_UP && key != USH_KEY_DOWN) e->goal = -1;
    e->typed = 0;
    switch (key) {
    case USH_KEY_A:
        e->doc.anchor = 0;
        move_to(e, p.len, true, false);
        break;
    case USH_KEY_Z:
    case USH_KEY_Y: {
        if (e->readonly) return 0;
        bool redo = key == USH_KEY_Y || shift;
        history *from = redo ? &e->redo : &e->undo;
        if (from->count) {
            push(redo ? &e->undo : &e->redo, p);
            e->doc = from->entries[--from->count];
            from->bytes -= e->doc.len;
            invalidate(e);
            return TE_HANDLED | TE_CHANGED;
        }
        break;
    }
    case USH_KEY_LEFT:
    case USH_KEY_RIGHT:
    case USH_KEY_BACKSPACE:
    case USH_KEY_DELETE: {
        size_t pos = p.caret;
        if (back) pos = (ctrl ? umber_word_prev : umber_grapheme_prev)(p.text, p.len, pos);
        else pos = (ctrl ? umber_word_next : umber_grapheme_next)(p.text, p.len, pos);
        if (key == USH_KEY_BACKSPACE || key == USH_KEY_DELETE) {
            if (e->readonly) return 0;
            if (a == b) {
                if (back) a = pos;
                else b = pos;
            }
            return replace(e, a, b, "", 0, false);
        }
        if (!ctrl && !shift && a != b) pos = back ? a : b;
        move_to(e, pos, shift, false);
        break;
    }
    case USH_KEY_HOME:
    case USH_KEY_END:
    case USH_KEY_UP:
    case USH_KEY_DOWN: {
        if (!arrange(e)) return 0;
        size_t i = current_row(e);
        row r = e->rows[i];
        if (key == USH_KEY_HOME) move_to(e, ctrl ? 0 : r.start, shift, false);
        else if (key == USH_KEY_END) move_to(e, ctrl ? p.len : r.end, shift, !ctrl);
        else {
            if (e->goal < 0) e->goal = caret_x(e, r);
            if (key == USH_KEY_UP && !i) move_to(e, 0, shift, false);
            else if (key == USH_KEY_DOWN && i + 1 == e->count) move_to(e, p.len, shift, false);
            else {
                r = e->rows[key == USH_KEY_UP ? i - 1 : i + 1];
                size_t pos = hit(e, r, e->goal);
                move_to(e, pos, shift, pos == r.end && r.start != r.end);
            }
        }
        break;
    }
    default: return 0;
    }
    return TE_HANDLED;
}

static int key_down(teach_edit *e, SDL_KeyboardEvent key, size_t a, size_t b) {
    bool ctrl = key.mod & SDL_KMOD_CTRL, shift = key.mod & SDL_KMOD_SHIFT;
    if (key.mod & (SDL_KMOD_ALT | SDL_KMOD_GUI)) return 0;
    if (ush_text_input_preedit(e->input).len) return TE_HANDLED;
    if (ctrl && (key.key == SDLK_C || key.key == SDLK_X)) {
        if (key.key == SDLK_X && e->readonly) return 0;
        char *s = te_selection(e);
        bool copied = s && SDL_SetClipboardText(s);
        free(s);
        if (copied && key.key == SDLK_X) return replace(e, a, b, "", 0, false);
        return TE_HANDLED;
    }
    if (ctrl && key.key == SDLK_V && !e->readonly) {
        char *s = SDL_GetClipboardText();
        int flags = s && *s ? replace(e, a, b, s, strlen(s), false) : TE_HANDLED;
        SDL_free(s);
        return flags;
    }
    ush_key k;
    switch (key.key) {
    case SDLK_RETURN:
    case SDLK_KP_ENTER:
        if (e->readonly) return completed(e);
        if (!e->multi) return 0;
        return replace(e, a, b, "\n", 1, false);
    case SDLK_BACKSPACE: k = USH_KEY_BACKSPACE; break;
    case SDLK_DELETE: k = USH_KEY_DELETE; break;
    case SDLK_LEFT: k = USH_KEY_LEFT; break;
    case SDLK_RIGHT: k = USH_KEY_RIGHT; break;
    case SDLK_UP: k = USH_KEY_UP; break;
    case SDLK_DOWN: k = USH_KEY_DOWN; break;
    case SDLK_HOME: k = USH_KEY_HOME; break;
    case SDLK_END: k = USH_KEY_END; break;
    case SDLK_A: k = USH_KEY_A; break;
    case SDLK_Z: k = USH_KEY_Z; break;
    case SDLK_Y: k = USH_KEY_Y; break;
    default: return 0;
    }
    if ((k == USH_KEY_A || k == USH_KEY_Z || k == USH_KEY_Y) && !ctrl) return 0;
    if (e->multi) return passage_key(e, k, ctrl, shift, a, b);
    if (e->readonly && (k == USH_KEY_DELETE || k == USH_KEY_BACKSPACE ||
                        k == USH_KEY_Z || k == USH_KEY_Y)) return 0;
    if (k == USH_KEY_HOME || k == USH_KEY_END) ctrl = false;
    ush_key_event native = {k, (ctrl ? USH_MOD_CTRL : 0) | (shift ? USH_MOD_SHIFT : 0)};
    bool changed = false;
    if (!ush_text_input_handle_key(e->input, native, NULL, SDL_GetTicks(), 0, NULL, &changed)) return 0;
    invalidate(e);
    return TE_HANDLED | (changed ? TE_CHANGED : 0);
}

int te_event(teach_edit *e, const SDL_Event *ev, float px, float py) {
    if (ev->type == SDL_EVENT_MOUSE_WHEEL && e->multi && arrange(e) && e->count > e->visible) {
        float dy = ev->wheel.y * (ev->wheel.direction == SDL_MOUSEWHEEL_FLIPPED ? -1 : 1);
        if (!dy || (dy > 0 && !e->first) || (dy < 0 && e->first + e->visible >= e->count)) return 0;
        float next = (float)e->first - copysignf(ceilf(fabsf(dy) * 3), dy);
        e->first = (size_t)fmaxf(0, fminf(next, (float)(e->count - e->visible)));
        return TE_HANDLED;
    }
    if (ev->type == SDL_EVENT_MOUSE_BUTTON_DOWN || ev->type == SDL_EVENT_MOUSE_BUTTON_UP ||
        ev->type == SDL_EVENT_MOUSE_MOTION) return pointer(e, ev, px - e->x, py - e->y);
    if (!ush_text_input_is_focused(e->input)) return 0;
    size_t a, b;
    range(e, &a, &b);
    if (ev->type == SDL_EVENT_KEY_DOWN) return key_down(e, ev->key, a, b);
    if (e->readonly) return 0;
    if (ev->type == SDL_EVENT_TEXT_INPUT && ev->text.text && *ev->text.text)
        return replace(e, a, b, ev->text.text, strlen(ev->text.text), true);
    if (ev->type == SDL_EVENT_TEXT_EDITING) {
        const char *s = ev->edit.text ? ev->edit.text : "";
        size_t n = strlen(s);
        if (valid(s, n)) {
            e->dragging = false;
            e->typed = 0;
            ush_text_input_set_preedit(e->input, s, n, ev->edit.start, ev->edit.length, 0, NULL, NULL);
            invalidate(e);
        }
        return TE_HANDLED;
    }
    return 0;
}

static umber_command fill(float x, float y, float w, float h, uint32_t color) {
    return (umber_command){.kind = UMBER_FILL, .x = x, .y = y, .w = w, .h = h, .colour = color};
}

size_t te_draw(teach_edit *e, umber_command *out, size_t cap, uint32_t ink,
               uint32_t wash, uint32_t accent, const char *placeholder, const char *highlight) {
    if (!cap || !arrange(e)) return 0;
    size_t a, b;
    range(e, &a, &b);
    const char *s = display(e);
    if (e->composition) {
        a = e->pre_start;
        b = e->pre_end;
    } else if (a == b && highlight && *highlight) {
        const char *match = strstr(s, highlight);
        if (match) {
            a = (size_t)(match - s);
            b = a + strlen(highlight);
        }
    }
    size_t count = 0, at = current_row(e);
    float stroke = fmaxf(1, roundf(e->size / 15));
    for (size_t i = e->first; i < e->count && i < e->first + e->visible && count < cap; i++) {
        row r = e->rows[i];
        float y = e->y + (i - e->first) * e->step;
        const char *line = s + r.start;
        uint32_t len = r.end - r.start, color = ink;
        if (a < b && b > r.start && a < r.end) {
            umber_text_sel_rect rects[32];
            uint32_t n = umber_text_selection_rects(e->g, line, len, e->size, 400, 0,
                a > r.start ? (uint32_t)a - r.start : 0, b < r.end ? (uint32_t)b - r.start : len, rects, 32);
            for (uint32_t j = 0; j < n && j < 32 && count < cap; j++) {
                float x = rects[j].x, w = fminf(rects[j].width, e->width - x);
                if (w <= 0) continue;
                out[count++] = e->composition
                    ? fill(e->x + x, y + e->step - stroke, w, stroke, accent)
                    : fill(e->x + x, y, w, e->step, wash);
            }
        }
        if (a <= r.end && b > r.end && i + 1 < e->count && e->rows[i+1].start > r.end && count < cap)
            out[count++] = fill(e->x + measure(e, line, len), y, 3 * stroke, e->step, wash);
        if (!*s && placeholder && *placeholder) {
            line = placeholder;
            len = (uint32_t)fit(e, line, strlen(line), false);
            color = (ink & 0x00ffffffu) | 0x99000000u;
        }
        if (len && count < cap && measure(e, line, len) <= e->width)
            out[count++] = (umber_command){.kind = UMBER_TEXT, .x = e->x, .y = y, .w = e->width,
                .h = e->step, .p = {e->size, 400, 1}, .colour = color, .text = line, .length = len};
        if (i == at && ush_text_input_is_focused(e->input) && count < cap) {
            float x = fminf(e->width, caret_x(e, r));
            out[count++] = fill(e->x + x, y, stroke, e->step, accent);
        }
    }
    if (e->count > e->visible && count < cap) {
        float track = e->visible * e->step;
        float thumb = fmaxf(6 * stroke, track * e->visible / e->count);
        float y = e->y + (track - thumb) * e->first / (e->count - e->visible);
        out[count++] = fill(e->x + e->width + 4 * stroke, y, 2 * stroke, thumb, wash);
    }
    return count;
}
