#ifndef DEPOSE_INDICATOR_DRAW_H
#define DEPOSE_INDICATOR_DRAW_H

#include "theme.h"

#include <stdbool.h>
#include <umber.h>

#define WIDTH 456
#define HEIGHT 140
#define LEVELS 13
#define PACKET_SIZE 4096

enum phase { IDLE, STARTING, RECORDING, PROCESSING, DELIVERED, FAILED, PHASE_COUNT };

struct status {
    enum phase phase;
    float levels[LEVELS];
    char caption[PACKET_SIZE];
};

struct motion {
    enum phase phase;
    float from[PHASE_COUNT];
    float bars[LEVELS];
    float appear_from;
    bool visible;
    double phase_at, visibility_at, last_frame;
    char caption[PACKET_SIZE];
    bool caption_visible;
    float caption_appear_from;
    double caption_at;
    float caption_width, caption_target_width;
};

struct drawing {
    umber_command commands[32];
    uint32_t count;
    int32_t clip[4];
    char caption[PACKET_SIZE];
    char fitted[PACKET_SIZE + 3];
    float caption_scale;
    umber_extent extent;
};

void motion_show(struct motion *motion, enum phase phase, double now);
void motion_phase(struct motion *motion, enum phase phase, double now);
void motion_visible(struct motion *motion, bool visible, double now);
double motion_hide_deadline(const struct motion *motion);
float motion_appear(const struct motion *motion, double now);
float motion_caption_appear(const struct motion *motion, double now);
void motion_step(struct motion *motion, const struct status *status, double now,
                 const struct theme *theme);
bool motion_animated(const struct motion *motion, const struct status *status, double now,
                 const struct theme *theme);
umber_frame draw(struct drawing *drawing, umber *g, const struct status *status,
                 struct motion *motion, float scale, double now, const struct theme *theme);

#endif
