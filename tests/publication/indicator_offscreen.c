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
        motion_step(&motion, &status, .25);
        umber_frame frame = draw(&drawing, g, &status, &motion, scale, .25);
        assert(frame.clear == 0 && frame.count == command_counts[phase]);
        if (phase != IDLE) {
            const umber_command *shadow = find(frame, UMBER_SHADOW);
            assert(shadow && shadow->w == 132 * scale && shadow->y == 52 * scale && shadow->p[0] == 18 * scale);
            const umber_command *body = find(frame, UMBER_FILL);
            assert(body && body->x == 154 * scale && body->y == 48 * scale && body->radii[0] == 22 * scale);
            assert(find(frame, UMBER_GRADIENT) && find(frame, UMBER_BORDER));
        }
        if (phase == STARTING) {
            const umber_command *arc = find(frame, UMBER_ARC);
            assert(arc && arc->w == 15 * scale && arc->p[2] == .72f);
        }
        if (phase == DELIVERED) {
            const umber_command *text = find(frame, UMBER_TEXT);
            assert(find(frame, UMBER_TURN));
            assert(text && text->p[0] == 13 * scale && strncmp(text->text, "…", strlen("…")) == 0);
            const char *tail = "café Ω";
            assert(text->length >= strlen(tail));
            assert(strcmp(text->text + text->length - strlen(tail), tail) == 0);
            assert(drawing.extent.width <= (WIDTH - 44) * scale);
        }

        umber_record record;
        umber_target_capture(target);
        assert(umber_draw(g, target, &frame, &record));
        assert(umber_target_read(target, pixels, bytes));
        assert(record.texts_past_box == 0);
        assert((record.glyphs_drawn > 0) == (phase == DELIVERED));
        assert(pixels[3] == 0 && pixels[bytes - 1] == 0);
        unsigned covered = 0;
        for (size_t i = 0; i < bytes; i += 4) {
            unsigned char alpha = pixels[i + 3];
            assert(pixels[i] <= alpha && pixels[i + 1] <= alpha && pixels[i + 2] <= alpha);
            covered += alpha > 0;
        }
        assert((covered > 0) == (phase != IDLE));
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
