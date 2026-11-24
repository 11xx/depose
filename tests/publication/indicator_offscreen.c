#include "draw.h"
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
        motion_step(&fast, &recording, i / 165.);
    for (int i = 1; i <= 12; i++)
        motion_step(&slow, &recording, i / 60.);
    assert(fabsf(fast.bars[0] - slow.bars[0]) < .00001f);
    assert(fast.bars[0] > .98f && fast.bars[0] < 1);

    recording.levels[0] = 0;
    motion_step(&fast, &recording, 30);
    assert(fast.bars[0] > .68f && fast.bars[0] < .71f); // dt clips at 50 ms.
    assert(motion_animated(&fast, &recording, 30));
    for (int i = 1; i <= 165; i++)
        motion_step(&fast, &recording, 30 + i / 165.);
    assert(!motion_animated(&fast, &recording, 31));

    motion_phase(&fast, FAILED, 31);
    assert(motion_animated(&fast, &recording, 31.17));
    assert(!motion_animated(&fast, &recording, 31.19));
    motion_visible(&fast, false, 32);
    float before = motion_appear(&fast, 32.06);
    assert(before > .8f && before < 1);
    motion_visible(&fast, true, 32.06);
    assert(fabsf(motion_appear(&fast, 32.06) - before) < .00001f);
    motion_visible(&fast, false, 33);
    assert(fabs(motion_hide_deadline(&fast) - 33.12) < .00001);
    assert(motion_appear(&fast, 33.13) == 0);

    // Smooth caption fade-in, width glide, and fade-out.
    struct motion cap;
    struct status live = {.phase = RECORDING};
    motion_show(&cap, RECORDING, 0);
    motion_step(&cap, &live, .20);
    assert(motion_caption_appear(&cap, .20) == 0);
    strcpy(live.caption, "hello");
    motion_step(&cap, &live, .20);
    assert(motion_caption_appear(&cap, .20) == 0);
    assert(motion_caption_appear(&cap, .26) > .8f && motion_caption_appear(&cap, .26) < 1);
    assert(motion_animated(&cap, &live, .26));
    assert(motion_caption_appear(&cap, .32) == 1);
    cap.caption_width = 70;
    cap.caption_target_width = 180;
    assert(motion_animated(&cap, &live, .35));
    for (int i = 1; i <= 40; i++)
        motion_step(&cap, &live, .32 + i / 60.);
    assert(fabsf(cap.caption_width - 180) < .001f);
    live.caption[0] = '\0';
    motion_step(&cap, &live, 1.0);
    assert(motion_animated(&cap, &live, 1.05));
    assert(motion_caption_appear(&cap, 1.05) > 0 && motion_caption_appear(&cap, 1.05) < 1);
    assert(cap.caption[0] != '\0');
    motion_step(&cap, &live, 1.11);
    assert(motion_caption_appear(&cap, 1.11) == 0);
    assert(cap.caption[0] == '\0');
    assert(!motion_animated(&cap, &live, 1.11));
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

static void phases(umber_backend *backend, umber *g, float scale) {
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
        motion_step(&motion, &status, 0);
        motion_step(&motion, &status, .25);
        umber_frame frame = draw(&drawing, g, &status, &motion, scale, .25);
        assert(frame.clear == 0 && frame.count == command_counts[phase]);
        if (phase != IDLE) {
            const umber_command *shadow = find(frame, UMBER_SHADOW);
            assert(shadow && shadow->w == 132 * scale && shadow->y == 61 * scale && shadow->p[0] == 14 * scale);
            const umber_command *body = find(frame, UMBER_FILL);
            assert(body && body->x == 162 * scale && body->y == 58 * scale && body->radii[0] == 22 * scale);
            assert(find(frame, UMBER_GRADIENT) && find(frame, UMBER_BORDER));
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
            motion_step(&quiet, &silent, .25);
            struct drawing silent_drawing = {0};
            umber_frame quiet_frame = draw(&silent_drawing, g, &silent, &quiet, scale, .25);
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
            umber_frame entrance = draw(&drawing, g, &status, &motion, scale, .03);
            umber_target_capture(target);
            assert(umber_draw(g, target, &entrance, &record));
            assert(umber_target_read(target, pixels, bytes));
            assert_unclipped_border(pixels, width, height);

            // Verify caption width expansion clips cleanly with zero texts_past_box.
            motion.caption_width = 72;
            umber_frame growing = draw(&drawing, g, &status, &motion, scale, .25);
            assert(growing.clip_count == 1 && growing.clips != NULL);
            umber_target_capture(target);
            assert(umber_draw(g, target, &growing, &record));
            assert(umber_target_read(target, pixels, bytes));
            assert(record.texts_past_box == 0);
            assert_unclipped_border(pixels, width, height);
        }
    }
    free(pixels);
    umber_target_close(target);
}

int main(int argc, char **argv) {
    animation();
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
    phases(backend, g, 1);
    phases(backend, g, 1.5f);
    phases(backend, g, 2);
    umber_close(g);
    uint32_t errors, warnings;
    umber_vulkan_validation(backend, &errors, &warnings);
    assert(errors == 0 && warnings == 0);
    umber_backend_close(backend);
    puts("18 validated offscreen phase/scale cases");
}
