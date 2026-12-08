#define main mic_picker_program_main
#include "mic_picker.c"
#undef main

#include <assert.h>

int studio_window(struct studio *studio) {
    (void)studio;
    return 0;
}

static float max_box_delta(struct control_box got, struct control_box want) {
    float dx = fabsf(got.x - want.x);
    float dy = fabsf(got.y - want.y);
    float dw = fabsf(got.w - want.w);
    float dh = fabsf(got.h - want.h);
    return fmaxf(fmaxf(dx, dy), fmaxf(dw, dh));
}

static void check_box(const char *name, struct control_box got, struct control_box want, float *max_delta) {
    float d = max_box_delta(got, want);
    if (d > *max_delta) {
        *max_delta = d;
    }
    if (d > 0.5f) {
        fprintf(stderr, "MISMATCH %s: got=(%.3f, %.3f, %.3f, %.3f) want=(%.3f, %.3f, %.3f, %.3f) delta=%.3f\n",
                name, got.x, got.y, got.w, got.h, want.x, want.y, want.w, want.h, d);
        exit(1);
    }
}

static void fill_items(struct studio *s, int count) {
    s->item_count = count;
    s->selected = 0;
    s->scroll = 0;
    snprintf(s->config_hint, sizeof(s->config_hint), "Config: /tmp/config.toml");
    for (int i = 0; i < count; i++) {
        s->items[i].is_default = (i == 0);
        s->items[i].available = true;
        snprintf(s->items[i].name, sizeof(s->items[i].name), "alsa_input.dev-%d", i);
        snprintf(s->items[i].title, sizeof(s->items[i].title), "Microphone %d — Café Ω 日本語", i);
        snprintf(s->items[i].subtitle, sizeof(s->items[i].subtitle), "Subtitle %d", i);
    }
}

static void verify_state(struct studio *s, umber *graphics, bool open, int count, int scroll, float *max_delta) {
    fill_items(s, count);
    s->open = open;
    s->scroll = scroll;
    (void)studio_frame(s, graphics, PICKER_WIDTH, PICKER_HEIGHT, 1.0f, 1.0f, 0.0);

    check_box("DROPDOWN", s->controls[DROPDOWN], (struct control_box){24.0f, 108.0f, 492.0f, 38.0f}, max_delta);
    check_box("USE_DEFAULT", s->controls[USE_DEFAULT], (struct control_box){24.0f, 326.0f, 112.0f, 30.0f}, max_delta);
    check_box("CANCEL", s->controls[CANCEL], (struct control_box){342.0f, 326.0f, 82.0f, 30.0f}, max_delta);
    check_box("SAVE", s->controls[SAVE], (struct control_box){434.0f, 326.0f, 82.0f, 30.0f}, max_delta);

    gishur_frame committed = gishur_committed_frame(s->layout);
    struct control_box box = {0};
    assert(find_box(&committed, LY_CARD, &box));
    check_box("CARD", box, (struct control_box){24.0f, 158.0f, 492.0f, 60.0f}, max_delta);
    assert(find_box(&committed, LY_STATUS_DOT, &box));
    check_box("STATUS_DOT", box, (struct control_box){38.0f, 174.0f, 8.0f, 8.0f}, max_delta);
    assert(find_box(&committed, LY_DIVIDER, &box));
    check_box("DIVIDER", box, (struct control_box){24.0f, 314.0f, 492.0f, 1.0f}, max_delta);

    if (!open) {
        check_box("menu_box_closed", s->menu_box, (struct control_box){0}, max_delta);
        for (int i = 0; i < MAX_VISIBLE; i++) {
            check_box("item_closed", s->controls[ITEM_FIRST + i], (struct control_box){0}, max_delta);
        }
        assert(!find_box(&committed, LY_SCROLL_TRACK, &box));
        return;
    }

    int visible = count < MAX_VISIBLE ? count : MAX_VISIBLE;
    bool scrollable = count > MAX_VISIBLE;
    float menu_h = (float)visible * 38.0f + 8.0f;
    float row_w = 492.0f - (scrollable ? 18.0f : 8.0f);
    check_box("menu_box_open", s->menu_box, (struct control_box){24.0f, 150.0f, 492.0f, menu_h}, max_delta);
    for (int i = 0; i < MAX_VISIBLE; i++) {
        struct control_box want = i < visible
            ? (struct control_box){28.0f, 154.0f + (float)i * 38.0f, row_w, 38.0f}
            : (struct control_box){0};
        check_box("item_open", s->controls[ITEM_FIRST + i], want, max_delta);
    }
    if (scrollable) {
        assert(find_box(&committed, LY_SCROLL_TRACK, &box));
        check_box("SCROLL_TRACK", box, (struct control_box){507.0f, 156.0f, 4.0f, menu_h - 12.0f}, max_delta);
    } else {
        assert(!find_box(&committed, LY_SCROLL_TRACK, &box));
    }
}

static void verify_run(struct studio *s, umber *graphics, float *max_delta) {
    verify_state(s, graphics, false, 3, 0, max_delta);
    verify_state(s, graphics, true, 3, 0, max_delta);
    verify_state(s, graphics, true, 7, 0, max_delta);
    verify_state(s, graphics, true, 7, 2, max_delta);

    /* Atomic retain-last-frame on solve failure. */
    struct control_box saved_controls[CONTROL_COUNT];
    struct control_box saved_menu = s->menu_box;
    memcpy(saved_controls, s->controls, sizeof(saved_controls));
    gishur_solve_config dummy = {.viewport_width = 540.0f, .viewport_height = 374.0f, .mode_flags = GISHUR_MODE_CORE};
    assert(gishur_frame_begin(s->layout, &dummy) == GISHUR_OK);
    s->open = false;
    (void)studio_frame(s, graphics, PICKER_WIDTH, PICKER_HEIGHT, 1.0f, 1.0f, 0.0);
    assert(memcmp(saved_controls, s->controls, sizeof(saved_controls)) == 0);
    assert(max_box_delta(saved_menu, s->menu_box) == 0.0f);
    gishur_frame_abort(s->layout);
}

int main(int argc, char **argv) {
    struct studio s = {.running = true, .focus = DROPDOWN};
    float max_delta = 0.0f;

    verify_run(&s, NULL, &max_delta);

    if (argc >= 2) {
        char why[512] = "";
        const umber_vulkan_options opts = {.frames_in_flight = 1, .validation = true, .cpu_retry = true};
        umber_backend *backend = umber_vulkan_open(&opts, why, sizeof(why));
        assert(backend != NULL);
        umber_face face = {.path = argv[1], .index = 0, .weight = 400};
        umber *graphics = umber_open(backend, &face, 1, why, sizeof(why));
        assert(graphics != NULL);
        verify_run(&s, graphics, &max_delta);
        umber_close(graphics);
        umber_backend_close(backend);
    }

    printf("mic_picker_parity ok max_delta=%.4f\n", (double)max_delta);
    return 0;
}
