#define main mic_picker_program_main
#include "mic_picker.c"
#undef main

#include <assert.h>

int studio_window(struct studio *studio) {
    (void)studio;
    return 0;
}

static void fill_items(struct studio *s, int count) {
    s->item_count = count;
    s->selected = 0;
    s->scroll = 0;
    s->running = true;
    s->focus = DROPDOWN;
    s->hover = NO_CONTROL;
    s->pressed = NO_CONTROL;
    snprintf(s->config_hint, sizeof(s->config_hint), "Config: /tmp/config.toml");
    for (int i = 0; i < count; i++) {
        s->items[i].is_default = (i == 0);
        s->items[i].available = true;
        snprintf(s->items[i].name, sizeof(s->items[i].name), "alsa_input.dev-%d", i);
        snprintf(s->items[i].title, sizeof(s->items[i].title), "Microphone %d", i);
        snprintf(s->items[i].subtitle, sizeof(s->items[i].subtitle), "Subtitle %d", i);
    }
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

static void assert_rect_edges(struct studio *s, enum control id, umber_rect r) {
    assert(r.w >= 1.0f && r.h >= 1.0f);
    float mid_x = r.x + floorf(r.w * 0.5f);
    float mid_y = r.y + floorf(r.h * 0.5f);

    /* Inside left/top/right-1/bottom-1 must HIT. */
    assert(probe_hover(s, r.x, r.y) == id);
    assert(probe_hover(s, r.x + r.w - 1.0f, r.y) == id);
    assert(probe_hover(s, r.x, r.y + r.h - 1.0f) == id);
    assert(probe_hover(s, r.x + r.w - 1.0f, r.y + r.h - 1.0f) == id);
    assert(probe_hover(s, mid_x, mid_y) == id);

    /* Outside left-1/top-1 and exact half-open right/bottom boundaries must MISS this control. */
    assert(probe_hover(s, r.x - 1.0f, mid_y) != id);
    assert(probe_hover(s, mid_x, r.y - 1.0f) != id);
    assert(probe_hover(s, r.x + r.w, mid_y) != id);
    assert(probe_hover(s, mid_x, r.y + r.h) != id);
}

struct scale_case {
    const char *name;
    int pixel_w;
    int pixel_h;
    float scale_x;
    float scale_y;
};

static void verify_scale_agreement(struct studio *s, struct scale_case sc) {
    /* 1. Closed menu: test DROPDOWN, USE_DEFAULT, CANCEL, SAVE on all 4 edges. */
    fill_items(s, 8);
    s->open = false;
    umber_frame closed = studio_frame(s, NULL, sc.pixel_w, sc.pixel_h, sc.scale_x, sc.scale_y, 0.0);
    assert(closed.count > 0U && closed.clip_count == 0U);
    if (strncmp(sc.name, "letterboxed", 11) != 0 && strncmp(sc.name, "asymmetric-950", 14) != 0) {
        assert(s->scale_x == sc.scale_x && s->scale_y == sc.scale_y);
        assert(s->origin_x == 0.0f && s->origin_y == 0.0f);
    }
    for (uint32_t i = 0; i < closed.count; i++) {
        const umber_command *cmd = &closed.commands[i];
        if (cmd->kind == UMBER_FILL || cmd->kind == UMBER_BORDER ||
            cmd->kind == UMBER_GRADIENT || cmd->kind == UMBER_SHADOW) {
            assert_whole_pixel_rect(cmd);
        }
    }
    for (enum control id = DROPDOWN; id <= SAVE; id++) {
        struct control_box b = s->controls[id];
        umber_rect r = snap_ui_rect(s, b.x, b.y, b.w, b.h);
        assert(has_painted_rect(&closed, UMBER_FILL, r));
        assert(has_painted_rect(&closed, UMBER_BORDER, r));
        assert_rect_edges(s, id, r);
    }

    /* 2. Open scrolled menu: test menu clip, popover items, seamless adjacent edges, and ghost-hit prevention. */
    fill_items(s, 8);
    s->open = true;
    s->scroll = 2;
    s->selected = 2;
    umber_frame opened = studio_frame(s, NULL, sc.pixel_w, sc.pixel_h, sc.scale_x, sc.scale_y, 0.0);
    assert(opened.count > 0U && opened.clip_count == 1U && opened.clips != NULL);

    gishur_frame committed = gishur_committed_frame(s->layout);
    struct control_box vp = {0};
    assert(find_box(&committed, LY_MENU_VIEWPORT, &vp));
    umber_rect vp_px = snap_ui_rect(s, vp.x, vp.y, vp.w, vp.h);
    assert(opened.clips[0] == (int32_t)vp_px.x);
    assert(opened.clips[1] == (int32_t)vp_px.y);
    assert(opened.clips[2] == (int32_t)vp_px.w);
    assert(opened.clips[3] == (int32_t)vp_px.h);

    umber_rect menu_px = snap_ui_rect(s, s->menu_box.x, s->menu_box.y, s->menu_box.w, s->menu_box.h);
    assert(has_painted_rect(&opened, UMBER_FILL, menu_px));
    assert(has_painted_rect(&opened, UMBER_BORDER, menu_px));

    /* Selected visible item 0 (index 2) is painted with UMBER_FILL at exact snapped row rect. */
    struct control_box first_row = s->controls[ITEM_FIRST];
    umber_rect first_px = snap_ui_rect(s, first_row.x, first_row.y, first_row.w, first_row.h);
    assert(has_painted_rect(&opened, UMBER_FILL, first_px));

    /* All visible rows agree with studio_pointer to 0 px and tile seamlessly without gap or overlap. */
    struct depose_snap_ctx snap_ctx = {0};
    gishur_hit_config hcfg = make_hit_config(s, &snap_ctx);
    umber_rect prev_r = {0};
    for (int i = 0; i < MAX_VISIBLE; i++) {
        enum control cid = (enum control)(ITEM_FIRST + i);
        struct control_box b = s->controls[cid];
        umber_rect r = snap_ui_rect(s, b.x, b.y, b.w, b.h);
        gishur_node_idx node = gishur_node_idx_invalid();
        assert(gishur_frame_find_box(&committed, gishur_id_make((uint64_t)(LY_MENU_ROW_BASE + s->scroll + i)),
                                     &node, NULL));
        gishur_rect vr = {0};
        assert(gishur_ctx_node_visible_rect(s->layout, node, &hcfg, &vr));
        assert(vr.x == r.x && vr.y == r.y && vr.width == r.w && vr.height == r.h);

        assert_rect_edges(s, cid, r);
        if (i > 0) {
            assert(r.y == prev_r.y + prev_r.h);
            float mid_x = r.x + floorf(r.w * 0.5f);
            assert(probe_hover(s, mid_x, r.y - 1.0f) == (enum control)(cid - 1));
            assert(probe_hover(s, mid_x, r.y) == cid);
        }
        prev_r = r;
    }

    /* Clipped off-screen rows (0, 1 above viewport; 6, 7 below viewport) must have empty visible rect. */
    const int clipped_indices[4] = {0, 1, 6, 7};
    for (int ci = 0; ci < 4; ci++) {
        gishur_node_idx node = gishur_node_idx_invalid();
        gishur_box raw_box = {0};
        assert(gishur_frame_find_box(&committed, gishur_id_make((uint64_t)(LY_MENU_ROW_BASE + clipped_indices[ci])),
                                     &node, &raw_box));
        assert(!gishur_ctx_node_visible_rect(s->layout, node, &hcfg, NULL));
        /* Probing inside the scrolled-off raw box must NEVER hit any menu item! */
        umber_rect raw_px = snap_ui_rect(s, raw_box.x, raw_box.y, raw_box.width, raw_box.height);
        float rx = raw_px.x + floorf(raw_px.w * 0.5f);
        float ry = raw_px.y + floorf(raw_px.h * 0.5f);
        enum control h = probe_hover(s, rx, ry);
        assert(h < ITEM_FIRST || h > ITEM_LAST);
    }

    /* Specifically probe over DROPDOWN (where scrolled-above row 1 sits): hits DROPDOWN, not item. */
    umber_rect trig_px = snap_ui_rect(s, s->controls[DROPDOWN].x, s->controls[DROPDOWN].y,
                                      s->controls[DROPDOWN].w, s->controls[DROPDOWN].h);
    assert(probe_hover(s, trig_px.x + floorf(trig_px.w * 0.5f), trig_px.y + floorf(trig_px.h * 0.5f)) == DROPDOWN);

    /* Specifically probe over USE_DEFAULT (where scrolled-below row 6 sits): NO_CONTROL on hover, dismisses on click. */
    umber_rect def_px = snap_ui_rect(s, s->controls[USE_DEFAULT].x, s->controls[USE_DEFAULT].y,
                                     s->controls[USE_DEFAULT].w, s->controls[USE_DEFAULT].h);
    float def_x = def_px.x + floorf(def_px.w * 0.5f);
    float def_y = def_px.y + floorf(def_px.h * 0.5f);
    assert(probe_hover(s, def_x, def_y) == NO_CONTROL);

    /* Verify popover topmost-first wins over covered underlying region (LY_CARD lies under rows 0..1). */
    struct control_box card = {0};
    assert(find_box(&committed, LY_CARD, &card));
    umber_rect card_px = snap_ui_rect(s, card.x, card.y, card.w, card.h);
    float ov_x = card_px.x + floorf(card_px.w * 0.5f);
    float ov_y = card_px.y + floorf(card_px.h * 0.5f);
    gishur_hit_result hits[32];
    uint32_t n = gishur_ctx_hit_test_all(s->layout, ov_x, ov_y, &hcfg, hits, 32U);
    assert(n >= 3U);
    /* Popover menu row/menu_box appears BEFORE LY_CARD in topmost-first order. */
    int pos_row = -1, pos_card = -1;
    for (uint32_t i = 0; i < n; i++) {
        if (hits[i].id.value >= (uint64_t)LY_MENU_ROW_BASE &&
            hits[i].id.value < (uint64_t)(LY_MENU_ROW_BASE + s->item_count)) {
            if (pos_row < 0) {
                pos_row = (int)i;
            }
        }
        if (hits[i].id.value == LY_CARD && pos_card < 0) {
            pos_card = (int)i;
        }
    }
    assert(pos_row >= 0 && pos_card > pos_row);

    /* Clicking inside scrollbar/menu padding stays open (does NOT dismiss). */
    struct control_box track = {0};
    assert(find_box(&committed, LY_SCROLL_TRACK, &track));
    umber_rect track_px = snap_ui_rect(s, track.x, track.y, track.w, track.h);
    assert(studio_pointer(s, track_px.x + floorf(track_px.w * 0.5f), track_px.y + floorf(track_px.h * 0.5f), 1));
    assert(s->open);
    assert(studio_pointer(s, track_px.x + floorf(track_px.w * 0.5f), track_px.y + floorf(track_px.h * 0.5f), 0));
    assert(s->open);

    /* Clicking outside menu (over USE_DEFAULT / scrolled-below row 6) dismisses cleanly without resetting selection. */
    assert(studio_pointer(s, def_x, def_y, 1));
    assert(!s->open);
    assert(s->selected == 2);
    assert(studio_pointer(s, def_x, def_y, 0));
    assert(!s->open);
    assert(s->selected == 2);

    /* Reopen, scroll live via studio_scroll, and click visible row 1 -> selects item (scroll + 1). */
    s->open = true;
    s->scroll = 0;
    s->selected = 0;
    (void)studio_frame(s, NULL, sc.pixel_w, sc.pixel_h, sc.scale_x, sc.scale_y, 0.0);
    assert(studio_scroll(s, 10.0f));
    assert(s->scroll == 1);
    umber_rect row1_px = snap_ui_rect(s, s->controls[ITEM_FIRST + 1].x, s->controls[ITEM_FIRST + 1].y,
                                      s->controls[ITEM_FIRST + 1].w, s->controls[ITEM_FIRST + 1].h);
    float r1x = row1_px.x + floorf(row1_px.w * 0.5f);
    float r1y = row1_px.y + floorf(row1_px.h * 0.5f);
    assert(studio_pointer(s, r1x, r1y, 1));
    assert(studio_pointer(s, r1x, r1y, 0));
    assert(!s->open);
    assert(s->selected == 2);

    fprintf(stderr, "mic_picker scale ok: %s (%dx%d sx=%.6f sy=%.6f)\n",
            sc.name, sc.pixel_w, sc.pixel_h, (double)sc.scale_x, (double)sc.scale_y);
}

static void verify_popover_wins_over_covered_button(struct studio *s) {
    /* Directly verify gishur_ctx_hit_test_all places popover rows ahead of an overlapping background button. */
    fill_items(s, 8);
    s->open = true;
    s->scroll = 0;
    (void)studio_frame(s, NULL, 675, 468, 950.0f / 760.0f, 751.0f / 600.0f, 0.0);

    /* Build a minimal gishur tree with a real background button at the same coordinates as a popover row
     * using depose_snap_gishur_rect, proving topmost-first ordering when overlapping. */
    gishur_solve_config cfg = {
        .viewport_width = (float)PICKER_WIDTH,
        .viewport_height = (float)PICKER_HEIGHT,
        .env_rev = gishur_rev_make(99U),
        .mode_flags = GISHUR_MODE_CORE | GISHUR_MODE_POPOVER,
        .text_host = {NULL, NULL},
    };
    assert(gishur_frame_begin(s->layout, &cfg) == GISHUR_OK);
    struct layout_builder b = {.ctx = s->layout, .anon_id = 0U, .status = GISHUR_OK};
    gishur_node_idx root = push_box(&b, next_anon_id(&b), gishur_node_idx_invalid(), GISHUR_AXIS_VERTICAL,
                                    gishur_size_fixed((float)PICKER_WIDTH), gishur_size_fixed((float)PICKER_HEIGHT),
                                    gishur_edges_make(24.0f, 24.0f, 20.0f, 18.0f), 0.0f);
    gishur_node_idx bg_btn = push_box(&b, gishur_id_make(USE_DEFAULT), root, GISHUR_AXIS_HORIZONTAL,
                                      gishur_size_fixed(200.0f), gishur_size_fixed(40.0f),
                                      gishur_edges_all(0.0f), 0.0f);
    gishur_attach pop = {
        .kind = GISHUR_ATTACH_POPOVER,
        .flags = 0U,
        .topology = gishur_topology_empty(),
        .data.popover = {
            .offset_x = 0.0f,
            .offset_y = 0.0f,
            .element_point = GISHUR_ANCHOR_LEFT_TOP,
            .target_point = GISHUR_ANCHOR_LEFT_TOP,
        },
    };
    pop.topology.anchor_target = bg_btn;
    gishur_attach_idx pai = gishur_attach_idx_invalid();
    assert(gishur_attach_push(s->layout, &pop, &pai) == GISHUR_OK);
    gishur_decl menu = gishur_decl_default(gishur_id_make(LY_MENU_BOX), root);
    menu.algo = GISHUR_ALGO_POPOVER;
    menu.axis = GISHUR_AXIS_VERTICAL;
    menu.width = gishur_size_fixed(200.0f);
    menu.height = gishur_size_fixed(40.0f);
    menu.attach = pai;
    gishur_node_idx mi = push_node(&b, &menu);
    (void)push_box(&b, gishur_id_make(LY_MENU_ROW_BASE), mi, GISHUR_AXIS_HORIZONTAL,
                   gishur_size_grow(0.0f, 0.0f), gishur_size_fixed(40.0f),
                   gishur_edges_all(0.0f), 0.0f);
    gishur_frame fr = {0};
    assert(b.status == GISHUR_OK && gishur_frame_commit(s->layout, &fr) == GISHUR_OK);

    s->scale_x = 950.0f / 760.0f;
    s->scale_y = 751.0f / 600.0f;
    s->origin_x = 0.0f;
    s->origin_y = 0.0f;
    umber_rect ov = snap_ui_rect(s, 24.0f, 20.0f, 200.0f, 40.0f);
    float cx = ov.x + floorf(ov.w * 0.5f);
    float cy = ov.y + floorf(ov.h * 0.5f);
    /* Topmost popover row wins over covered USE_DEFAULT button! */
    assert(hit(s, cx, cy) == ITEM_FIRST);
}

int main(void) {
    struct studio s = {0};

    const struct scale_case cases[] = {
        {"1.0x", 540, 374, 1.0f, 1.0f},
        {"1.25x", 675, 468, 675.0f / 540.0f, 468.0f / 374.0f},
        {"1.5x", 810, 561, 1.5f, 1.5f},
        {"2.0x", 1080, 748, 2.0f, 2.0f},
        {"asymmetric-675x469", 675, 469, 675.0f / 540.0f, 469.0f / 374.0f},
        {"asymmetric-950/760x751/600", 675, 468, 950.0f / 760.0f, 751.0f / 600.0f},
        {"letterboxed-1.25x", 900, 468, 1.25f, 1.25f},
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        verify_scale_agreement(&s, cases[i]);
    }
    verify_popover_wins_over_covered_button(&s);

    printf("mic_picker_pointer_precision ok\n");
    return 0;
}
