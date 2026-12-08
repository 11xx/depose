#define main customize_program_main
#include "customize.c"
#undef main

#include <assert.h>

int studio_window(struct studio *studio) {
    (void)studio;
    return 0;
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

static bool has_painted_rect(const umber_frame *frame, umber_kind kind, umber_rect want) {
    for (uint32_t i = 0; i < frame->count; i++) {
        const umber_command *cmd = &frame->commands[i];
        if (cmd->kind == (uint16_t)kind && cmd->x == want.x && cmd->y == want.y &&
            cmd->w == want.w && cmd->h == want.h) {
            return true;
        }
    }
    return false;
}

static void assert_whole_pixel_rect(const umber_command *cmd) {
    assert(cmd->x == floorf(cmd->x));
    assert(cmd->y == floorf(cmd->y));
    assert(cmd->w == floorf(cmd->w));
    assert(cmd->h == floorf(cmd->h));
}

static enum control probe_hover(struct studio *s, float px, float py) {
    (void)studio_pointer(s, px, py, -1);
    return s->hover;
}

static void assert_rect_edges(struct studio *s, enum control id, umber_rect r, bool check_outer_miss) {
    assert(r.w >= 1.0f && r.h >= 1.0f);
    float mid_x = r.x + floorf(r.w * 0.5f);
    float mid_y = r.y + floorf(r.h * 0.5f);

    /* All 4 interior corners must HIT. */
    assert(probe_hover(s, r.x, r.y) == id);
    assert(probe_hover(s, r.x + r.w - 1.0f, r.y) == id);
    assert(probe_hover(s, r.x, r.y + r.h - 1.0f) == id);
    assert(probe_hover(s, r.x + r.w - 1.0f, r.y + r.h - 1.0f) == id);
    assert(probe_hover(s, mid_x, mid_y) == id);

    /* All 4 exterior boundaries (including exact half-open right/bottom edges) must MISS this control. */
    assert(probe_hover(s, r.x - 1.0f, mid_y) != id);
    assert(probe_hover(s, mid_x, r.y - 1.0f) != id);
    assert(probe_hover(s, r.x + r.w, mid_y) != id);
    assert(probe_hover(s, mid_x, r.y + r.h) != id);

    if (check_outer_miss) {
        assert(probe_hover(s, r.x - 1.0f, mid_y) == NO_CONTROL);
        assert(probe_hover(s, mid_x, r.y - 1.0f) == NO_CONTROL);
        assert(probe_hover(s, r.x + r.w, mid_y) == NO_CONTROL);
        assert(probe_hover(s, mid_x, r.y + r.h) == NO_CONTROL);
    }
}

struct scale_case {
    const char *name;
    int pixel_w;
    int pixel_h;
    float scale_x;
    float scale_y;
};

static void verify_scale_agreement(struct studio *s, struct scale_case sc) {
    const int slots[2] = {0, 6};
    for (int si = 0; si < 2; si++) {
        s->slot = slots[si];
        s->hover = NO_CONTROL;
        s->pressed = NO_CONTROL;
        s->sliding = NO_CONTROL;
        umber_picker_pointer_up(&s->picker);
        refresh_theme(s);

        umber_frame frame = studio_frame(s, NULL, sc.pixel_w, sc.pixel_h, sc.scale_x, sc.scale_y, 0.45);
        assert(frame.count > 0U);
        assert(frame.clip_count >= 1U && frame.clips != NULL);
        if (strcmp(sc.name, "letterboxed-1.25x") != 0) {
            assert(s->scale_x == sc.scale_x && s->scale_y == sc.scale_y);
            assert(s->origin_x == 0.0f && s->origin_y == 0.0f);
        } else {
            assert(s->origin_x > 0.0f && s->origin_y == 0.0f);
        }

        /* Verify stage gradient and stage clip agree to 0 px. */
        gishur_frame committed = gishur_committed_frame(s->layout);
        struct control_box stage_box = {0};
        assert(find_box(&committed, LY_PREVIEW_STAGE, &stage_box));
        umber_rect stage_px = snap_ui_rect(s, stage_box.x, stage_box.y, stage_box.w, stage_box.h);
        assert(has_painted_rect(&frame, UMBER_GRADIENT, stage_px));
        assert(frame.clips[0] == (int32_t)stage_px.x);
        assert(frame.clips[1] == (int32_t)stage_px.y);
        assert(frame.clips[2] == (int32_t)stage_px.w);
        assert(frame.clips[3] == (int32_t)stage_px.h);

        /* Every non-pill snapped primitive lands on whole device pixels. */
        for (uint32_t i = 0; i < frame.count; i++) {
            const umber_command *cmd = &frame.commands[i];
            if (cmd->clip != 0U) {
                continue;
            }
            if (cmd->kind == UMBER_FILL || cmd->kind == UMBER_BORDER ||
                cmd->kind == UMBER_GRADIENT || cmd->kind == UMBER_SHADOW) {
                assert_whole_pixel_rect(cmd);
            }
        }

        struct depose_snap_ctx snap_ctx = {0};
        gishur_hit_config hcfg = make_hit_config(s, &snap_ctx);

        for (enum control id = SYSTEM; id < CONTROL_COUNT; id++) {
            struct control_box b = s->controls[id];
            if (b.w <= 0.0f || b.h <= 0.0f) {
                continue;
            }
            umber_rect r = snap_ui_rect(s, b.x, b.y, b.w, b.h);
            gishur_node_idx node = gishur_node_idx_invalid();
            assert(gishur_frame_find_box(&committed, gishur_id_make((uint64_t)id), &node, NULL));
            gishur_rect vr = {0};
            assert(gishur_ctx_node_visible_rect(s->layout, node, &hcfg, &vr));
            assert(vr.x == r.x && vr.y == r.y && vr.width == r.w && vr.height == r.h);

            if (is_slider(id)) {
                /* Track background fill uses exact snapped horizontal bounds. */
                float track_y = id == SHEEN ? b.y + 11.0f : b.y + 8.0f;
                umber_rect track_fill = snap_ui_rect(s, b.x, track_y, b.w, 4.0f);
                assert(has_painted_rect(&frame, UMBER_FILL, track_fill));
                /* Ergonomic slider hit expansion (+7 logical px X) is half-open exact and non-overlapping. */
                umber_rect er = snap_ui_rect(s, b.x - 7.0f, b.y, b.w + 14.0f, b.h);
                assert_rect_edges(s, id, er, true);
            } else if (is_picker_bar(id)) {
                if (id == PICK_ALPHA) {
                    assert(has_painted_rect(&frame, UMBER_GRADIENT, r));
                }
                umber_rect er = snap_ui_rect(s, b.x - 7.0f, b.y - 3.0f, b.w + 14.0f, b.h + 6.0f);
                assert_rect_edges(s, id, er, true);
            } else if (id == PICK_SV) {
                assert(has_painted_rect(&frame, UMBER_FILL, r));
                assert(has_painted_rect(&frame, UMBER_GRADIENT, r));
                assert_rect_edges(s, id, r, true);
            } else {
                /* Standard buttons: painted fill + border agree to 0 px with studio_pointer on all 4 edges. */
                assert(has_painted_rect(&frame, UMBER_FILL, r));
                assert(has_painted_rect(&frame, UMBER_BORDER, r));
                assert_rect_edges(s, id, r, true);
            }
        }
    }
    fprintf(stderr, "customize scale ok: %s (%dx%d sx=%.6f sy=%.6f)\n",
            sc.name, sc.pixel_w, sc.pixel_h, (double)sc.scale_x, (double)sc.scale_y);
}

static void verify_picker_and_sliders_device_pixels(struct studio *s, struct scale_case sc) {
    s->slot = 0; /* Surface slot enables PICK_ALPHA and SHEEN */
    s->hover = NO_CONTROL;
    s->pressed = NO_CONTROL;
    s->sliding = NO_CONTROL;
    umber_picker_pointer_up(&s->picker);
    refresh_theme(s);
    (void)studio_frame(s, NULL, sc.pixel_w, sc.pixel_h, sc.scale_x, sc.scale_y, 0.45);

    /* PICK_SV device-pixel tracking and half-open right/bottom rejection. */
    umber_rect sv = snap_ui_rect(s, s->controls[PICK_SV].x, s->controls[PICK_SV].y,
                                 s->controls[PICK_SV].w, s->controls[PICK_SV].h);
    assert(studio_pointer(s, sv.x + sv.w, sv.y + floorf(sv.h * 0.5f), 1));
    assert(s->picker.drag == PICKER_RELEASED);
    assert(studio_pointer(s, sv.x + floorf(sv.w * 0.5f), sv.y + sv.h, 1));
    assert(s->picker.drag == PICKER_RELEASED);

    assert(studio_pointer(s, sv.x + sv.w * 0.25f, sv.y + sv.h * 0.25f, 1));
    assert(s->picker.drag == PICKER_SV);
    assert(fabsf(s->picker.saturation - 0.25f) < 1e-4f);
    assert(fabsf(s->picker.value - 0.75f) < 1e-4f);
    assert(studio_pointer(s, sv.x + sv.w * 0.75f, sv.y + sv.h * 0.50f, -1));
    assert(fabsf(s->picker.saturation - 0.75f) < 1e-4f);
    assert(fabsf(s->picker.value - 0.50f) < 1e-4f);
    assert(studio_pointer(s, sv.x + sv.w * 0.75f, sv.y + sv.h * 0.50f, 0));
    assert(s->picker.drag == PICKER_RELEASED);

    /* PICK_HUE device-pixel tracking. */
    umber_rect hue = snap_ui_rect(s, s->controls[PICK_HUE].x, s->controls[PICK_HUE].y,
                                  s->controls[PICK_HUE].w, s->controls[PICK_HUE].h);
    float hue_y = hue.y + floorf(hue.h * 0.5f);
    assert(studio_pointer(s, hue.x + hue.w * 0.5f, hue_y, 1));
    assert(s->picker.drag == PICKER_HUE);
    assert(fabsf(s->picker.hue - 180.0f) < 1e-3f);
    assert(studio_pointer(s, hue.x + hue.w * 0.25f, hue_y, -1));
    assert(fabsf(s->picker.hue - 90.0f) < 1e-3f);
    assert(studio_pointer(s, hue.x + hue.w * 0.25f, hue_y, 0));
    assert(s->picker.drag == PICKER_RELEASED);

    /* PICK_ALPHA device-pixel tracking. */
    umber_rect alpha = snap_ui_rect(s, s->controls[PICK_ALPHA].x, s->controls[PICK_ALPHA].y,
                                    s->controls[PICK_ALPHA].w, s->controls[PICK_ALPHA].h);
    float alpha_y = alpha.y + floorf(alpha.h * 0.5f);
    assert(studio_pointer(s, alpha.x + alpha.w * 0.6f, alpha_y, 1));
    assert(s->picker.drag == PICKER_ALPHA);
    assert(fabsf(s->picker.alpha - 0.6f) < 1e-3f);
    assert(studio_pointer(s, alpha.x + alpha.w * 0.8f, alpha_y, -1));
    assert(fabsf(s->picker.alpha - 0.8f) < 1e-3f);
    assert(studio_pointer(s, alpha.x + alpha.w * 0.8f, alpha_y, 0));
    assert(s->picker.drag == PICKER_RELEASED);

    /* Sliders (BLUR, OPACITY, MARGIN, SHEEN) track accurately in device pixels. */
    const enum control sliders[4] = {BLUR, OPACITY, MARGIN, SHEEN};
    for (int i = 0; i < 4; i++) {
        enum control id = sliders[i];
        umber_rect tr = snap_ui_rect(s, s->controls[id].x, s->controls[id].y,
                                     s->controls[id].w, s->controls[id].h);
        float cy = tr.y + floorf(tr.h * 0.5f);
        assert(studio_pointer(s, tr.x, cy, 1));
        assert(s->sliding == id);
        if (id == BLUR) {
            assert(fabsf(s->theme.shadow_blur - 0.0f) < 1e-4f);
        } else if (id == OPACITY) {
            assert(fabsf(s->theme.shadow_opacity - 0.0f) < 1e-4f);
        } else if (id == MARGIN) {
            assert(s->theme.bottom_margin == 0);
        } else {
            assert(fabsf(s->theme.sheen_alpha - 0.0f) < 1e-4f);
        }

        assert(studio_pointer(s, tr.x + tr.w * 0.5f, cy, -1));
        if (id == BLUR) {
            assert(fabsf(s->theme.shadow_blur - 9.0f) < 1e-4f);
        } else if (id == OPACITY) {
            assert(fabsf(s->theme.shadow_opacity - 0.43f) < 1e-4f);
        } else if (id == MARGIN) {
            assert(s->theme.bottom_margin == 150);
        } else {
            assert(fabsf(s->theme.sheen_alpha - 0.25f) < 1e-4f);
        }

        assert(studio_pointer(s, tr.x + tr.w, cy, -1));
        if (id == BLUR) {
            assert(fabsf(s->theme.shadow_blur - 18.0f) < 1e-4f);
        } else if (id == OPACITY) {
            assert(fabsf(s->theme.shadow_opacity - 0.85f) < 1e-4f);
        } else if (id == MARGIN) {
            assert(s->theme.bottom_margin == 300);
        } else {
            assert(fabsf(s->theme.sheen_alpha - 0.50f) < 1e-4f);
        }

        assert(studio_pointer(s, tr.x + tr.w, cy, 0));
        assert(s->sliding == NO_CONTROL);
    }

    /* Verify Wayland logical_to_pixel conversion hits exact target button. */
    float px = 0.0f, py = 0.0f;
    umber_logical_to_pixel(650.0f, 46.0f, sc.scale_x, sc.scale_y, &px, &py);
    assert(probe_hover(s, px, py) == EDIT_LIGHT);
}

int main(void) {
    struct studio s;
    init_studio(&s);

    const struct scale_case cases[] = {
        {"1.0x", 760, 600, 1.0f, 1.0f},
        {"1.25x", 950, 750, 1.25f, 1.25f},
        {"1.5x", 1140, 900, 1.5f, 1.5f},
        {"2.0x", 1520, 1200, 2.0f, 2.0f},
        {"asymmetric-950x751", 950, 751, 950.0f / 760.0f, 751.0f / 600.0f},
        {"letterboxed-1.25x", 1250, 750, 1.25f, 1.25f},
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        verify_scale_agreement(&s, cases[i]);
    }

    const struct scale_case drag_cases[] = {
        {"1.25x", 950, 750, 1.25f, 1.25f},
        {"1.5x", 1140, 900, 1.5f, 1.5f},
        {"asymmetric-950x751", 950, 751, 950.0f / 760.0f, 751.0f / 600.0f},
    };
    for (size_t i = 0; i < sizeof(drag_cases) / sizeof(drag_cases[0]); i++) {
        verify_picker_and_sliders_device_pixels(&s, drag_cases[i]);
    }

    json_object_put(s.config);
    printf("customize_pointer_precision ok\n");
    return 0;
}
