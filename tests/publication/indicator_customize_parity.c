#define main customize_program_main
#include "customize.c"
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

static void expected_controls(int slot, struct control_box out[CONTROL_COUNT]) {
    memset(out, 0, sizeof(struct control_box) * CONTROL_COUNT);
    for (int i = 0; i < 3; i++) {
        out[SYSTEM + i] = (struct control_box){250.0f + 70.0f * (float)i, 33.0f, 65.0f, 30.0f};
    }
    out[EDIT_DARK] = (struct control_box){492.0f, 33.0f, 116.0f, 30.0f};
    out[EDIT_LIGHT] = (struct control_box){614.0f, 33.0f, 122.0f, 30.0f};
    out[BACKDROP_DARK] = (struct control_box){600.0f, 94.0f, 54.0f, 25.0f};
    out[BACKDROP_LIGHT] = (struct control_box){660.0f, 94.0f, 64.0f, 25.0f};
    for (int i = 0; i < 5; i++) {
        out[PHASE_FIRST + i] = (struct control_box){24.0f + (float)i * 144.0f, 245.0f, 136.0f, 30.0f};
    }
    const float preset_w[6] = {67.0f, 58.0f, 67.0f, 80.0f, 57.0f, 111.0f};
    float px = 24.0f;
    for (int i = 0; i < 6; i++) {
        out[PRESET_FIRST + i] = (struct control_box){px, 310.0f, preset_w[i], 26.0f};
        px += preset_w[i] + 4.0f;
    }
    for (int i = 0; i < 8; i++) {
        out[SLOT_FIRST + i] = (struct control_box){
            24.0f + (float)(i % 4) * 115.0f,
            369.0f + (float)(i / 4) * 31.0f,
            108.0f,
            26.0f,
        };
    }
    if (slot >= 6) {
        out[ACCENT_RIM] = (struct control_box){630.0f, 283.0f, 43.0f, 25.0f};
        out[ACCENT_GLYPH] = (struct control_box){677.0f, 283.0f, 59.0f, 25.0f};
    }
    out[BLUR] = (struct control_box){139.0f, 433.0f, 262.0f, 21.0f};
    out[OPACITY] = (struct control_box){139.0f, 459.0f, 262.0f, 21.0f};
    out[MARGIN] = (struct control_box){139.0f, 485.0f, 262.0f, 21.0f};
    if (slot == 0) {
        out[SHEEN] = (struct control_box){225.0f, 515.0f, 174.0f, 24.0f};
    }
    out[REDUCED] = (struct control_box){24.0f, 515.0f, 135.0f, 26.0f};

    bool has_opacity = slot < 2;
    float field_h = 224.0f - (has_opacity ? 80.0f : 56.0f);
    out[PICK_SV] = (struct control_box){509.0f, 314.0f, 218.0f, field_h};
    out[PICK_HUE] = (struct control_box){509.0f, 314.0f + field_h + 10.0f, 218.0f, 14.0f};
    if (has_opacity) {
        out[PICK_ALPHA] = (struct control_box){509.0f, 314.0f + field_h + 34.0f, 218.0f, 14.0f};
    }
    out[OVERLAY] = (struct control_box){24.0f, 562.0f, 136.0f, 28.0f};
    out[LIVE_TRANSCRIPT] = (struct control_box){169.0f, 562.0f, 140.0f, 28.0f};
    out[LIVE_LINES_2] = (struct control_box){318.0f, 562.0f, 64.0f, 28.0f};
    out[LIVE_LINES_3] = (struct control_box){386.0f, 562.0f, 64.0f, 28.0f};
    out[RESET] = (struct control_box){472.0f, 562.0f, 82.0f, 28.0f};
    out[CANCEL] = (struct control_box){563.0f, 562.0f, 82.0f, 28.0f};
    out[SAVE] = (struct control_box){654.0f, 562.0f, 82.0f, 28.0f};
}

static void init_studio(struct studio *s) {
    *s = (struct studio){.running = true};
    s->config = json_object_new_object();
    for (int i = 0; i < 6; i++) {
        for (int light = 0; light < 2; light++) {
            s->presets[i][light] = light ? theme_default_light() : theme_default_dark();
        }
    }
    refresh_theme(s);
    motion_show(&s->motion, RECORDING, 0.0);
    choose_phase(s, RECORDING, 0.0);
}

static void verify_run(struct studio *s, umber *graphics, float *max_delta) {
    const int slots[4] = {0, 1, 2, 6};
    for (int idx = 0; idx < 4; idx++) {
        s->slot = slots[idx];
        refresh_theme(s);
        (void)studio_frame(s, graphics, STUDIO_WIDTH, STUDIO_HEIGHT, 1.0f, 1.0f, 0.45);
        struct control_box want[CONTROL_COUNT];
        expected_controls(s->slot, want);
        for (enum control id = SYSTEM; id < CONTROL_COUNT; id++) {
            char label_buf[32];
            snprintf(label_buf, sizeof(label_buf), "slot=%d ctrl=%d", s->slot, (int)id);
            check_box(label_buf, s->controls[id], want[id], max_delta);
        }

        gishur_frame committed = gishur_committed_frame(s->layout);
        struct control_box box = {0};
        assert(find_box(&committed, LY_PREVIEW_STAGE, &box));
        check_box("PREVIEW_STAGE", box, (struct control_box){24.0f, 82.0f, 712.0f, 153.0f}, max_delta);
        assert(find_box(&committed, LY_PICKER_HOST, &box));
        check_box("PICKER_HOST", box, (struct control_box){509.0f, 314.0f, 218.0f, 224.0f}, max_delta);
        assert(find_box(&committed, LY_EDITOR_DIVIDER, &box));
        check_box("EDITOR_DIVIDER", box, (struct control_box){491.0f, 288.0f, 1.0f, 251.0f}, max_delta);
        assert(find_box(&committed, LY_FOOTER_DIVIDER, &box));
        check_box("FOOTER_DIVIDER", box, (struct control_box){24.0f, 551.0f, 712.0f, 1.0f}, max_delta);

        assert(hit(s, 10.0f, 10.0f) == NO_CONTROL);
        assert(hit(s, 650.0f, 46.0f) == EDIT_LIGHT);
        assert(hit(s, 111.0f, 320.0f) == PRESET_FIRST + 1);
        assert(hit(s, 550.0f, 350.0f) == PICK_SV);
        assert(hit(s, 644.0f, 409.0f) == PICK_SV);
        assert(hit(s, 200.0f, 443.0f) == BLUR);
        assert(hit(s, 133.0f, 443.0f) == BLUR);
        assert(hit(s, 131.0f, 443.0f) == NO_CONTROL);
        assert(hit(s, 90.0f, 577.0f) == OVERLAY);
        assert(hit(s, 350.0f, 577.0f) == LIVE_LINES_2);
        assert(hit(s, 418.0f, 577.0f) == LIVE_LINES_3);
    }

    /* Atomic retain-last-frame on solve failure: leave a frame open so begin fails with GISHUR_ERR_STATE. */
    struct control_box saved[CONTROL_COUNT];
    memcpy(saved, s->controls, sizeof(saved));
    gishur_solve_config dummy = {.viewport_width = 760.0f, .viewport_height = 600.0f, .mode_flags = GISHUR_MODE_CORE};
    assert(gishur_frame_begin(s->layout, &dummy) == GISHUR_OK);
    s->slot = 0;
    (void)studio_frame(s, graphics, STUDIO_WIDTH, STUDIO_HEIGHT, 1.0f, 1.0f, 0.45);
    assert(memcmp(saved, s->controls, sizeof(saved)) == 0);
    gishur_frame_abort(s->layout);
}

int main(int argc, char **argv) {
    struct studio s;
    init_studio(&s);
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

    json_object_put(s.config);
    printf("customize_parity ok max_delta=%.4f\n", (double)max_delta);
    return 0;
}
