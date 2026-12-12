#include "teach_edit.h"

#include <assert.h>
#include <stdlib.h>
#include <string.h>

static int key(teach_edit *e, SDL_Keycode code, SDL_Keymod mod) {
    SDL_Event ev = {.key = {.type = SDL_EVENT_KEY_DOWN, .key = code, .mod = mod}};
    return te_event(e, &ev, 0, 0);
}

static int input(teach_edit *e, const char *s) {
    SDL_Event ev = {.text = {.type = SDL_EVENT_TEXT_INPUT, .text = s}};
    return te_event(e, &ev, 0, 0);
}

static int mouse(teach_edit *e, uint32_t type, float x, float y, int clicks) {
    SDL_Event ev = {.button = {.type = type, .button = SDL_BUTTON_LEFT, .clicks = clicks}};
    return te_event(e, &ev, x, y);
}

static void selected(teach_edit *e, const char *s) {
    char *selection = te_selection(e);
    assert(selection && !strcmp(selection, s));
    free(selection);
}

static size_t draw(teach_edit *e, umber_command *out) {
    return te_draw(e, out, 64, 1, 2, 3, "placeholder", "Mosaic");
}

static void editing(umber *g, bool multi) {
    teach_edit *e = te_new(multi, false);
    assert(e);
    te_layout(e, g, 0, 0, 250, 100, 1);
    assert(!input(e, "unfocused"));
    te_focus(e, true);
    umber_command out[64];
    assert(draw(e, out) == 2 && out[0].text && !strcmp(out[0].text, "placeholder"));
    assert(input(e, "maçã e\u0301👩‍💻") == (TE_HANDLED | TE_CHANGED));
    assert(!(input(e, "\xff") & TE_CHANGED));
    key(e, SDLK_LEFT, SDL_KMOD_SHIFT);
    selected(e, "👩‍💻");
    assert(!te_set(e, "maçã e\u0301👩‍💻"));
    selected(e, "👩‍💻");
    key(e, SDLK_X, SDL_KMOD_CTRL);
    assert(!strcmp(te_text(e), "maçã e\u0301"));
    key(e, SDLK_BACKSPACE, 0);
    assert(!strcmp(te_text(e), "maçã "));
    key(e, SDLK_V, SDL_KMOD_CTRL);
    assert(!strcmp(te_text(e), "maçã 👩‍💻"));
    assert(key(e, SDLK_Z, SDL_KMOD_CTRL) & TE_CHANGED);
    assert(!strcmp(te_text(e), "maçã "));
    assert(key(e, SDLK_Z, SDL_KMOD_CTRL | SDL_KMOD_SHIFT) & TE_CHANGED);
    assert(!strcmp(te_text(e), "maçã 👩‍💻"));
    key(e, SDLK_A, SDL_KMOD_CTRL);
    SDL_Event ime = {.edit = {.type = SDL_EVENT_TEXT_EDITING, .text = "漢字", .start = 1}};
    assert(te_event(e, &ime, 0, 0) == TE_HANDLED);
    assert(!strcmp(te_text(e), "maçã 👩‍💻"));
    size_t n = draw(e, out);
    assert(n >= 3 && out[n - 2].kind == UMBER_TEXT && !strcmp(out[n - 2].text, "漢字"));
    assert(key(e, SDLK_RETURN, 0) == TE_HANDLED);
    assert(input(e, "字") & TE_CHANGED);
    assert(!strcmp(te_text(e), "字"));
    assert((key(e, SDLK_RETURN, 0) & TE_CHANGED) == (multi ? TE_CHANGED : 0));
    assert(SDL_SetClipboardText("a\nb\r\nc\td"));
    assert(key(e, SDLK_V, SDL_KMOD_CTRL) & TE_CHANGED);
    assert(!strcmp(te_text(e), multi ? "字\na\nb\r\nc\td" : "字a b c d"));
    assert(te_set(e, "fresh"));
    assert(!(key(e, SDLK_Z, SDL_KMOD_CTRL) & TE_CHANGED));
    te_free(e);
}

static void transcript(umber *g) {
    teach_edit *e = te_new(true, true);
    assert(te_set(e, "Mosaic 10\r\nSão Paulo\n\n東京"));
    te_focus(e, true);
    te_layout(e, g, 10, 20, 440, 220, 2);
    umber_command out[64];
    assert(draw(e, out) >= 5 && out[0].kind == UMBER_FILL && out[0].colour == 2);
    assert(mouse(e, SDL_EVENT_MOUSE_BUTTON_DOWN, 31, 50, 2) == TE_HANDLED);
    assert(mouse(e, SDL_EVENT_MOUSE_BUTTON_UP, 31, 50, 2) == (TE_HANDLED | TE_SELECTED));
    selected(e, "Mosaic");
    /* Release can be the first event with the final pointer location. */
    assert(mouse(e, SDL_EVENT_MOUSE_BUTTON_DOWN, 440, 100, 1) == TE_HANDLED);
    assert(mouse(e, SDL_EVENT_MOUSE_BUTTON_UP, 31, 50, 1) & TE_SELECTED);
    selected(e, "Mosaic 10\r\nSão Paulo");
    assert(mouse(e, SDL_EVENT_MOUSE_BUTTON_DOWN, 31, 50, 1) == TE_HANDLED);
    assert(mouse(e, SDL_EVENT_MOUSE_MOTION, 440, 100, 0) == TE_HANDLED);
    assert(mouse(e, SDL_EVENT_MOUSE_BUTTON_UP, 440, 100, 1) & TE_SELECTED);
    selected(e, "Mosaic 10\r\nSão Paulo");
    assert(!(input(e, "no") & TE_CHANGED));
    key(e, SDLK_X, SDL_KMOD_CTRL);
    key(e, SDLK_V, SDL_KMOD_CTRL);
    key(e, SDLK_DELETE, 0);
    assert(!strcmp(te_text(e), "Mosaic 10\r\nSão Paulo\n\n東京"));
    key(e, SDLK_HOME, SDL_KMOD_CTRL);
    key(e, SDLK_DOWN, SDL_KMOD_SHIFT);
    assert(key(e, SDLK_RETURN, 0) & TE_SELECTED);
    selected(e, "Mosaic 10\r\n");
    key(e, SDLK_DOWN, SDL_KMOD_SHIFT);
    key(e, SDLK_DOWN, SDL_KMOD_SHIFT);
    selected(e, "Mosaic 10\r\nSão Paulo\n\n");
    key(e, SDLK_C, SDL_KMOD_CTRL);
    char *clip = SDL_GetClipboardText();
    assert(clip && !strcmp(clip, "Mosaic 10\r\nSão Paulo\n\n"));
    SDL_free(clip);
    te_free(e);
}

static void wrapped(umber *g) {
    teach_edit *e = te_new(true, false);
    const char *s = "one two three four five six seven eight nine zero\n"
                    "e\u0301e\u0301e\u0301👩‍💻aaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n";
    assert(te_set(e, s));
    te_focus(e, true);
    te_layout(e, g, 0, 0, 103, 80, 1);
    umber_command out[64];
    assert(draw(e, out) == 5);
    assert(out[0].kind == UMBER_TEXT && out[2].kind == UMBER_TEXT);
    size_t first = out[0].length, second = out[2].length;
    assert(out[0].text[first - 1] == ' ');
    key(e, SDLK_END, SDL_KMOD_SHIFT);
    char *span = te_selection(e);
    assert(span && strlen(span) == first && !memcmp(span, s, first));
    free(span);
    key(e, SDLK_HOME, SDL_KMOD_CTRL);
    mouse(e, SDL_EVENT_MOUSE_BUTTON_DOWN, 10, 20, 1);
    mouse(e, SDL_EVENT_MOUSE_MOTION, 10, 60, 0);
    assert(mouse(e, SDL_EVENT_MOUSE_BUTTON_UP, 10, 60, 1) == TE_HANDLED);
    span = te_selection(e);
    assert(span && strlen(span) == first + second && !memcmp(span, s, first + second));
    free(span);
    assert(input(e, "change\n") & TE_CHANGED);
    assert(!strcmp(te_text(e) + 7, s + first + second));
    assert(key(e, SDLK_Z, SDL_KMOD_CTRL) & TE_CHANGED);
    assert(!strcmp(te_text(e), s));
    key(e, SDLK_HOME, SDL_KMOD_CTRL);
    SDL_Event wheel = {.wheel = {.type = SDL_EVENT_MOUSE_WHEEL, .y = -1}};
    assert(te_event(e, &wheel, 20, 20) == TE_HANDLED);
    te_layout(e, g, 0, 0, 103, 80, 1);
    assert(draw(e, out) && out[0].text != te_text(e));
    te_layout(e, g, 0, 0, 103, 600, 1);
    size_t n = draw(e, out), bytes = 0;
    for (size_t i = 0; i < n; ++i) {
        if (out[i].kind != UMBER_TEXT) continue;
        if (s[bytes] == '\n') bytes++;
        assert(out[i].text == te_text(e) + bytes);
        bytes += out[i].length;
        assert(umber_grapheme_snap(s, strlen(s), bytes) == bytes);
    }
    assert(bytes + 1 == strlen(s));
    key(e, SDLK_END, SDL_KMOD_CTRL);
    assert(input(e, "last") & TE_CHANGED);
    assert(!strcmp(te_text(e) + strlen(s), "last"));
    te_free(e);
}

static void narrow(umber *g) {
    teach_edit *e = te_new(false, false);
    te_focus(e, true);
    assert(te_set(e, "abcdefghiáéíóúabcdefghiáéíóú"));
    te_layout(e, g, 0, 0, 90, 34, 1);
    umber_command out[64];
    assert(draw(e, out) == 2);
    assert(out[0].kind == UMBER_TEXT && out[0].text > te_text(e));
    assert(out[0].text + out[0].length == te_text(e) + strlen(te_text(e)));
    const char *suffix = out[0].text;
    mouse(e, SDL_EVENT_MOUSE_BUTTON_DOWN, 10, 17, 1);
    assert(draw(e, out) && out[0].text == suffix);
    mouse(e, SDL_EVENT_MOUSE_BUTTON_UP, 80, 17, 1);
    selected(e, suffix);
    key(e, SDLK_HOME, 0);
    assert(draw(e, out) && out[0].text == te_text(e));
    assert(te_draw(e, out, 1, 1, 2, 3, NULL, NULL) == 1);
    SDL_Event ime = {.edit = {.type = SDL_EVENT_TEXT_EDITING, .text = "å", .start = 1}};
    assert(te_event(e, &ime, 0, 0) == TE_HANDLED);
    assert(draw(e, out) >= 3);
    te_focus(e, false);
    assert(draw(e, out) == 1 && out[0].text == te_text(e));
    te_free(e);
}

int main(int argc, char **argv) {
    assert(argc == 2);
    assert(SDL_Init(SDL_INIT_VIDEO));
    assert(!strcmp(SDL_GetCurrentVideoDriver(), "dummy"));
    umber_face face = {.path = argv[1], .weight = 400};
    char why[512];
    umber *g = umber_open(NULL, &face, 1, why, sizeof why);
    assert(g);
    editing(g, false);
    editing(g, true);
    transcript(g);
    wrapped(g);
    narrow(g);
    umber_close(g);
    SDL_Quit();
    return 0;
}
