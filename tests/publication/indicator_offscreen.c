#include "draw.h"
#include "picker.h"
#include <json-c/json.h>
#include <umber_vulkan.h>

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void animation(void) {
    struct motion fast, slow;
    struct status recording = {.phase = RECORDING, .levels = {1}};
    motion_show(&fast, RECORDING, 0);
    motion_show(&slow, RECORDING, 0);
    assert(motion_appear(&fast, 0) == 0);
    assert(motion_appear(&fast, .07) > .8f);
    assert(motion_appear(&fast, .14) == 1);
    for (int i = 1; i <= 33; i++)
        motion_step(&fast, &recording, i / 165., NULL);
    for (int i = 1; i <= 12; i++)
        motion_step(&slow, &recording, i / 60., NULL);
    assert(fabsf(fast.bars[0] - slow.bars[0]) < .00001f);
    assert(fast.bars[0] > .98f && fast.bars[0] < 1);

    recording.levels[0] = 0;
    motion_step(&fast, &recording, 30, NULL);
    assert(fast.bars[0] > .68f && fast.bars[0] < .71f); // dt clips at 50 ms.
    assert(motion_animated(&fast, &recording, 30, NULL));
    for (int i = 1; i <= 165; i++)
        motion_step(&fast, &recording, 30 + i / 165., NULL);
    assert(!motion_animated(&fast, &recording, 31, NULL));

    motion_phase(&fast, FAILED, 31);
    assert(motion_animated(&fast, &recording, 31.17, NULL));
    assert(!motion_animated(&fast, &recording, 31.19, NULL));
    motion_visible(&fast, false, 32);
    float before = motion_appear(&fast, 32.06);
    assert(before > .8f && before < 1);
    motion_visible(&fast, true, 32.06);
    assert(fabsf(motion_appear(&fast, 32.06) - before) < .00001f);
    motion_visible(&fast, false, 33);
    assert(fabs(motion_hide_deadline(&fast) - 33.12) < .00001);
    assert(motion_appear(&fast, 33.13) == 0);

    // Smooth caption expand-from-center, width glide, and collapse-to-center.
    struct motion cap;
    struct status live = {.phase = RECORDING};
    motion_show(&cap, RECORDING, 0);
    motion_step(&cap, &live, .20, NULL);
    assert(motion_caption_appear(&cap, .20) == 0);
    strcpy(live.caption, "hello");
    motion_step(&cap, &live, .20, NULL);
    assert(motion_caption_appear(&cap, .20) == 0);
    assert(motion_caption_appear(&cap, .29) > .7f && motion_caption_appear(&cap, .29) < .8f);
    assert(motion_animated(&cap, &live, .29, NULL));
    assert(motion_caption_appear(&cap, .38) == 1);
    cap.caption_width = 70;
    cap.caption_target_width = 180;
    assert(motion_animated(&cap, &live, .40, NULL));
    for (int i = 1; i <= 40; i++)
        motion_step(&cap, &live, .38 + i / 60., NULL);
    assert(fabsf(cap.caption_width - 180) < .001f);
    live.caption[0] = '\0';
    motion_step(&cap, &live, 1.0, NULL);
    assert(motion_animated(&cap, &live, 1.09, NULL));
    assert(fabsf(motion_caption_appear(&cap, 1.09) - .5f) < .001f);
    assert(cap.caption[0] != '\0');
    motion_step(&cap, &live, 1.19, NULL);
    assert(motion_caption_appear(&cap, 1.19) == 0);
    assert(cap.caption[0] == '\0');
    assert(!motion_animated(&cap, &live, 1.19, NULL));
}

static void assert_unclipped_border(const unsigned char *pixels, int width, int height) {
    for (int x = 0; x < width; x++) {
        assert(pixels[x * 4 + 3] == 0);
        assert(pixels[((size_t)(height - 1) * width + x) * 4 + 3] == 0);
    }
    for (int y = 0; y < height; y++) {
        assert(pixels[((size_t)y * width) * 4 + 3] == 0);
        assert(pixels[((size_t)y * width + (width - 1)) * 4 + 3] == 0);
    }
}

static const umber_command *find(umber_frame frame, umber_kind kind) {
    for (uint32_t i = 0; i < frame.count; i++)
        if (frame.commands[i].kind == kind)
            return &frame.commands[i];
    return NULL;
}

static void phases(umber_backend *backend, umber *g, float scale, const struct theme *theme) {
    char why[512];
    int width = (int)(WIDTH * scale), height = (int)(HEIGHT * scale);
    umber_target *target = umber_offscreen_target(backend, width, height, why, sizeof(why));
    assert(target);
    size_t bytes = (size_t)width * height * 4;
    unsigned char *pixels = malloc(bytes);
    assert(pixels);
    struct drawing drawing = {0};
    for (enum phase phase = IDLE; phase < PHASE_COUNT; phase++) {
        static const uint32_t command_counts[] = {0, 5, 17, 7, 12, 6};
        struct status status = {.phase = phase};
        if (phase == DELIVERED) {
            for (int i = 0; i < 28; i++)
                strcat(status.caption, "préfixe αβγ ");
            strcat(status.caption, "café Ω");
        }
        struct motion motion;
        motion_show(&motion, phase, 0);
        status.levels[6] = 1;
        motion_step(&motion, &status, 0, theme);
        motion_step(&motion, &status, .25, theme);
        umber_frame frame = draw(&drawing, g, &status, &motion, scale, .25, theme);
        assert(frame.clear == 0 && frame.count == command_counts[phase]);
        if (phase != IDLE) {
            const umber_command *shadow = find(frame, UMBER_SHADOW);
            assert(shadow && shadow->w == 132 * scale && shadow->y == (HEIGHT - 79) * scale &&
                   shadow->p[0] == (theme ? theme->shadow_blur : 14) * scale);
            const umber_command *body = find(frame, UMBER_FILL);
            assert(body && body->x == 162 * scale && body->y == (HEIGHT - 82) * scale && body->radii[0] == 22 * scale);
            assert(fabsf(((float)HEIGHT * scale - (body->y + body->h * .5f)) - 60.f * scale) < .01f);
            assert(find(frame, UMBER_GRADIENT) && find(frame, UMBER_BORDER));
            assert((body->colour & 0xffffff) == (theme ? theme->surface : 0x161211));
        }
        if (phase == STARTING) {
            const umber_command *arc = find(frame, UMBER_ARC);
            assert(arc && arc->w == 15 * scale && arc->p[2] == .72f);
        }
        if (phase == RECORDING) {
            const umber_command *active_rim = find(frame, UMBER_BORDER);
            struct motion quiet;
            struct status silent = {.phase = RECORDING};
            motion_show(&quiet, RECORDING, 0);
            motion_step(&quiet, &silent, .25, theme);
            struct drawing silent_drawing = {0};
            umber_frame quiet_frame = draw(&silent_drawing, g, &silent, &quiet, scale, .25, theme);
            const umber_command *quiet_rim = find(quiet_frame, UMBER_BORDER);
            assert(active_rim && quiet_rim && (active_rim->colour >> 24) > (quiet_rim->colour >> 24));
        }
        if (phase == DELIVERED) {
            const umber_command *text = find(frame, UMBER_TEXT);
            assert(find(frame, UMBER_TURN));
            assert(text && text->p[0] == 13 * scale && strncmp(text->text, "…", strlen("…")) == 0);
            const char *tail = "café Ω";
            assert(text->length >= strlen(tail));
            assert(strcmp(text->text + text->length - strlen(tail), tail) == 0);
            assert(drawing.extent.width <= (WIDTH - 60) * scale);
        }

        umber_record record;
        umber_target_capture(target);
        assert(umber_draw(g, target, &frame, &record));
        assert(umber_target_read(target, pixels, bytes));
        assert(record.texts_past_box == 0);
        assert((record.glyphs_drawn > 0) == (phase == DELIVERED));
        assert_unclipped_border(pixels, width, height);
        unsigned covered = 0;
        for (size_t i = 0; i < bytes; i += 4) {
            unsigned char alpha = pixels[i + 3];
            assert(pixels[i] <= alpha && pixels[i + 1] <= alpha && pixels[i + 2] <= alpha);
            covered += alpha > 0;
        }
        assert((covered > 0) == (phase != IDLE));

        if (phase == DELIVERED) {
            // Verify the shadow stays unclipped during the initial downward slide-in too.
            umber_frame entrance = draw(&drawing, g, &status, &motion, scale, .03, theme);
            umber_target_capture(target);
            assert(umber_draw(g, target, &entrance, &record));
            assert(umber_target_read(target, pixels, bytes));
            assert_unclipped_border(pixels, width, height);

            // Verify caption width expansion clips cleanly with zero texts_past_box.
            motion.caption_width = 72;
            umber_frame growing = draw(&drawing, g, &status, &motion, scale, .25, theme);
            assert(growing.clip_count == 1 && growing.clips != NULL);
            umber_target_capture(target);
            assert(umber_draw(g, target, &growing, &record));
            assert(umber_target_read(target, pixels, bytes));
            assert(record.texts_past_box == 0);
            assert_unclipped_border(pixels, width, height);

            // Verify caption collapses horizontally to a centered circle at fixed y before fading out.
            struct motion collapse = motion;
            collapse.caption_width = collapse.caption_target_width;
            struct status cleared = {.phase = DELIVERED};
            motion_step(&collapse, &cleared, .30, theme);
            // Near end of collapse (u=0.75 -> appear=0.156): pure 28px circle, no text, fixed y=HEIGHT-122.
            umber_frame ball = draw(&drawing, g, &cleared, &collapse, scale, .30 + .135, theme);
            assert(find(ball, UMBER_TEXT) == NULL);
            const umber_command *cap_fill = NULL;
            for (uint32_t i = 0; i < ball.count; i++)
                if (ball.commands[i].kind == UMBER_FILL && fabsf(ball.commands[i].y - (HEIGHT - 122) * scale) < .01f)
                    cap_fill = &ball.commands[i];
            assert(cap_fill && fabsf(cap_fill->w - 28 * scale) < .01f &&
                   fabsf(cap_fill->x - (WIDTH / 2.f - 14) * scale) < .01f);
            // Mid-collapse (u=0.50 -> appear=0.50): narrower than target, clipped cleanly at fixed y=HEIGHT-122.
            umber_frame mid = draw(&drawing, g, &cleared, &collapse, scale, .30 + .09, theme);
            assert(find(mid, UMBER_TEXT) != NULL && mid.clip_count == 1);
            umber_target_capture(target);
            assert(umber_draw(g, target, &mid, &record));
            assert(umber_target_read(target, pixels, bytes));
            assert(record.texts_past_box == 0);
            assert_unclipped_border(pixels, width, height);
        }
    }
    free(pixels);
    umber_target_close(target);
}

static void picker(void) {
    for (unsigned r = 0; r < 256; r += 17)
        for (unsigned g = 0; g < 256; g += 17)
            for (unsigned b = 0; b < 256; b += 17) {
                uint32_t rgb = r | g << 8 | b << 16;
                float hue, saturation, value;
                umber_rgb_to_hsv(rgb, &hue, &saturation, &value);
                assert(umber_hsv_to_rgb(hue, saturation, value) == rgb);
            }
    struct umber_picker p = {.value = 1, .alpha = 1};
    umber_picker_layout(&p, 10, 10, 140, 220, true);
    assert(!umber_picker_pointer_down(&p, 0, 0));
    assert(umber_picker_pointer_down(&p, 80, 80));
    assert(p.drag == PICKER_SV && p.saturation == .5f && p.value == .5f);
    assert(umber_picker_pointer_move(&p, 200, 0));
    assert(p.saturation == 1 && p.value == 1);
    umber_picker_pointer_up(&p);
    assert(!umber_picker_pointer_move(&p, 80, 80));
    assert(umber_picker_pointer_down(&p, 80, p.hue_bar.y + 3));
    assert(p.drag == PICKER_HUE && p.hue == 180);
    umber_picker_pointer_up(&p);
    assert(umber_picker_pointer_down(&p, 80, p.alpha_bar.y + 3));
    assert(p.drag == PICKER_ALPHA && p.alpha == .5f);
    umber_command commands[UMBER_PICKER_COMMANDS];
    assert(umber_picker_draw(&p, commands, 0xffffffff) == UMBER_PICKER_COMMANDS);
    assert(strcmp(p.label, "#00FFFF  50%") == 0);
    umber_picker_layout(&p, 10, 10, 140, 220, false);
    assert(!umber_picker_pointer_down(&p, 80, p.alpha_bar.y + 3));
}

static const umber_command *find_caption_fill(umber_frame frame, float scale) {
    const umber_command *last = NULL;
    for (uint32_t i = 0; i < frame.count; i++) {
        const umber_command *c = &frame.commands[i];
        if (c->kind == UMBER_FILL && c->y + c->h <= (HEIGHT - 93) * scale) {
            last = c;
        }
    }
    return last;
}

static uint32_t count_texts(umber_frame frame, const umber_command *out[4]) {
    uint32_t n = 0;
    for (uint32_t i = 0; i < frame.count; i++) {
        if (frame.commands[i].kind == UMBER_TEXT && n < 4) {
            out[n++] = &frame.commands[i];
        }
    }
    return n;
}

static void render_and_check(umber *g, umber_target *target, unsigned char *pixels, size_t bytes,
                             int width, int height, umber_frame frame) {
    umber_record record;
    umber_target_capture(target);
    assert(umber_draw(g, target, &frame, &record));
    assert(umber_target_read(target, pixels, bytes));
    assert(record.texts_past_box == 0);
    assert(record.glyphs_drawn > 0);
    assert_unclipped_border(pixels, width, height);
}

static void rolling_live(umber_backend *backend, umber *g, float scale, const struct theme *base) {
    char why[512];
    int width = (int)(WIDTH * scale), height = (int)(HEIGHT * scale);
    umber_target *target = umber_offscreen_target(backend, width, height, why, sizeof(why));
    assert(target);
    size_t bytes = (size_t)width * height * 4;
    unsigned char *pixels = malloc(bytes);
    assert(pixels);

    struct theme theme = base ? *base : theme_default_dark();
    theme.live_transcript = true;
    theme.live_transcript_lines = 2;
    theme.reduced_motion = false;

    const float cap_bottom = (HEIGHT - 94.f) * scale;
    const float pill_top = (HEIGHT - 82.f) * scale;
    struct drawing drawing = {0};
    struct motion motion;
    struct status status = {.phase = RECORDING, .levels = {[6] = .7f}};
    motion_show(&motion, RECORDING, 0);

    // 1) Short phrase starts as a single-line compact bubble above the fixed waveform pill.
    snprintf(status.caption, sizeof(status.caption), "Hello world");
    motion_step(&motion, &status, 0, &theme);
    motion_step(&motion, &status, .30, &theme);
    umber_frame f1 = draw(&drawing, g, &status, &motion, scale, .30, &theme);
    const umber_command *pill1 = find(f1, UMBER_FILL);
    const umber_command *cap1 = find_caption_fill(f1, scale);
    const umber_command *texts[4] = {0};
    assert(pill1 && fabsf(pill1->y - pill_top) < .01f);
    assert(cap1 && fabsf(cap1->h - 28.f * scale) < .01f);
    assert(fabsf((cap1->y + cap1->h) - cap_bottom) < .01f);
    float cap1_y = cap1->y;
    assert(count_texts(f1, texts) == 1);
    render_and_check(g, target, pixels, bytes, width, height, f1);

    // 2) Wrapping onto 2 lines expands UP only while bottom stays anchored at cap_bottom.
    snprintf(status.caption, sizeof(status.caption),
             "Live captions wrap naturally across compact lines as you speak right now");
    motion_step(&motion, &status, .35, &theme);
    umber_frame f2 = draw(&drawing, g, &status, &motion, scale, .35, &theme);
    for (int i = 1; i <= 30; i++) {
        motion_step(&motion, &status, .35 + i * .02, &theme);
        f2 = draw(&drawing, g, &status, &motion, scale, .35 + i * .02, &theme);
    }
    const umber_command *cap2 = find_caption_fill(f2, scale);
    assert(cap2 && cap2->h > 28.f * scale && cap2->y < cap1_y);
    assert(fabsf((cap2->y + cap2->h) - cap_bottom) < .01f);
    float cap2_y = cap2->y, cap2_h = cap2->h;
    assert(count_texts(f2, texts) == 2);
    assert(fabsf(texts[0]->x - texts[1]->x) < .01f); // Left-aligned multiline.
    assert(texts[1]->y > texts[0]->y);
    float stable_x = texts[0]->x;
    float stable_w = motion.caption_target_width;
    render_and_check(g, target, pixels, bytes, width, height, f2);

    // 3) In-place revision on line 2 does not trigger a roll or horizontal jump.
    snprintf(status.caption, sizeof(status.caption),
             "Live captions wrap naturally across compact lines as you speak today");
    motion_step(&motion, &status, 1.00, &theme);
    umber_frame f2_rev = draw(&drawing, g, &status, &motion, scale, 1.00, &theme);
    assert(motion.caption_roll_offset == 0.f && motion.caption_roll_line[0] == '\0');
    assert(fabsf(motion.caption_target_width - stable_w) < .01f);
    assert(count_texts(f2_rev, texts) == 2 && fabsf(texts[0]->x - stable_x) < .01f);
    render_and_check(g, target, pixels, bytes, width, height, f2_rev);

    // 4) Growing past 2 lines rolls out the oldest whole line smoothly and converges cleanly.
    snprintf(status.caption, sizeof(status.caption),
             "Live captions wrap naturally across compact lines as you speak today keeping the newest phrase clear above the waveform");
    motion_step(&motion, &status, 1.05, &theme);
    umber_frame f_roll = draw(&drawing, g, &status, &motion, scale, 1.05, &theme);
    assert(motion.caption_roll_offset > 0.f && motion.caption_roll_line[0] != '\0');
    assert(f_roll.clip_count == 1 && count_texts(f_roll, texts) == 3); // 1 outgoing + 2 visible.
    assert(motion_animated(&motion, &status, 1.05, &theme));
    render_and_check(g, target, pixels, bytes, width, height, f_roll);
    for (int i = 1; i <= 30; i++) {
        motion_step(&motion, &status, 1.05 + i * .02, &theme);
        f_roll = draw(&drawing, g, &status, &motion, scale, 1.05 + i * .02, &theme);
    }
    assert(motion.caption_roll_offset == 0.f && motion.caption_roll_line[0] == '\0');
    assert(count_texts(f_roll, texts) == 2);
    assert(strstr(texts[1]->text, "waveform") != NULL);
    render_and_check(g, target, pixels, bytes, width, height, f_roll);

    // 5) Switching to 3-line cap expands UP further while waveform pill and caption bottom stay fixed.
    theme.live_transcript_lines = 3;
    snprintf(status.caption, sizeof(status.caption),
             "Live captions wrap cleanly above the meter as you speak so the newest words stay easy to read while earlier lines gently roll out of view across two or three compact lines.");
    for (int i = 0; i <= 30; i++) {
        motion_step(&motion, &status, 1.70 + i * .02, &theme);
        f_roll = draw(&drawing, g, &status, &motion, scale, 1.70 + i * .02, &theme);
    }
    const umber_command *cap3 = find_caption_fill(f_roll, scale);
    const umber_command *pill3 = find(f_roll, UMBER_FILL);
    assert(pill3 && fabsf(pill3->y - pill_top) < .01f);
    assert(cap3 && cap3->h > cap2_h && cap3->y < cap2_y);
    assert(fabsf((cap3->y + cap3->h) - cap_bottom) < .01f);
    assert(count_texts(f_roll, texts) == 3);
    assert(fabsf(texts[0]->x - texts[1]->x) < .01f && fabsf(texts[1]->x - texts[2]->x) < .01f);
    render_and_check(g, target, pixels, bytes, width, height, f_roll);

    // 6) Long unbroken UTF-8 token wraps safely across lines without overflowing boxes or borders.
    status.caption[0] = '\0';
    for (int i = 0; i < 20; i++) {
        size_t cur = strlen(status.caption);
        snprintf(status.caption + cur, sizeof(status.caption) - cur, "caféΩαβγ");
    }
    motion_step(&motion, &status, 2.40, &theme);
    umber_frame f_utf8 = draw(&drawing, g, &status, &motion, scale, 2.40, &theme);
    assert(count_texts(f_utf8, texts) >= 2);
    render_and_check(g, target, pixels, bytes, width, height, f_utf8);

    // 7) Reduced motion snaps immediately with zero roll animation.
    theme.reduced_motion = true;
    theme.live_transcript_lines = 2;
    snprintf(status.caption, sizeof(status.caption),
             "One two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty twenty-one");
    motion_step(&motion, &status, 2.50, &theme);
    umber_frame f_rm = draw(&drawing, g, &status, &motion, scale, 2.50, &theme);
    assert(motion.caption_roll_offset == 0.f && motion.caption_roll_line[0] == '\0');
    assert(!motion_animated(&motion, &status, 2.50, &theme));
    assert(count_texts(f_rm, texts) == 2);
    render_and_check(g, target, pixels, bytes, width, height, f_rm);

    free(pixels);
    umber_target_close(target);
}

static void reduced_motion(void) {
    struct theme theme = theme_default_light();
    struct json_object *palette = json_tokener_parse(
        "{\"surface\":\"#214365\",\"bottom_margin\":400,\"reduced_motion\":true}");
    assert(theme_from_json(&theme, palette));
    json_object_put(palette);
    assert(theme.surface == 0x654321 && theme.bottom_margin == 400);
    struct motion motion;
    struct status status = {.phase = STARTING};
    motion_show(&motion, STARTING, 0);
    motion_step(&motion, &status, 0, &theme);
    assert(!motion_animated(&motion, &status, 0, &theme));
    struct drawing drawing = {0};
    umber_frame frame = draw(&drawing, NULL, &status, &motion, 1, 0, &theme);
    assert(frame.count == 5 && find(frame, UMBER_ARC)->p[1] == 0);
    assert(find(frame, UMBER_FILL)->colour == (0xf0000000 | 0x654321));
    frame = draw(&drawing, NULL, &status, &motion, 1, .24, &theme);
    assert(find(frame, UMBER_ARC)->p[1] == 0);
    motion_visible(&motion, false, .24);
    assert(draw(&drawing, NULL, &status, &motion, 1, .24, &theme).count == 0);

    palette = json_tokener_parse("{\"shadow_blur\":19,\"surface\":\"#abcdef\"}");
    assert(!theme_from_json(&theme, palette));
    assert(theme.surface == 0x654321 && theme.shadow_blur == 14);
    json_object_put(palette);
}

int main(int argc, char **argv) {
    animation();
    picker();
    reduced_motion();
    if (argc == 1)
        return 0;
    assert(argc == 2);
    char why[512] = "";
    assert(umber_vulkan_load(why, sizeof(why)));
    const umber_vulkan_options options = {.frames_in_flight = 2, .cpu = true, .validation = true};
    umber_backend *backend = umber_vulkan_open(&options, why, sizeof(why));
    if (!backend)
        fprintf(stderr, "%s\n", why);
    assert(backend);
    const umber_face face = {.path = argv[1], .weight = 400};
    umber *g = umber_open(backend, &face, 1, why, sizeof(why));
    assert(g);
    struct theme light = theme_default_light();
    light.shadow_blur = 18;
    light.shadow_opacity = .85f;
    light.caption_surface = 0x285adc;
    for (int scale = 2; scale <= 4; scale++) {
        phases(backend, g, scale / 2.f, NULL);
        phases(backend, g, scale / 2.f, &light);
        rolling_live(backend, g, scale / 2.f, NULL);
        rolling_live(backend, g, scale / 2.f, &light);
    }
    umber_close(g);
    uint32_t errors, warnings;
    umber_vulkan_validation(backend, &errors, &warnings);
    assert(errors == 0 && warnings == 0);
    umber_backend_close(backend);
    puts("36 validated offscreen phase/scale/palette cases");
}
