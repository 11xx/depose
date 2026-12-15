#ifndef DEPOSE_INDICATOR_DRAW_H
#define DEPOSE_INDICATOR_DRAW_H

#include "theme.h"

#include <stdbool.h>
#include <stdint.h>
#include <umber.h>

#define WIDTH 456
#define HEIGHT 188
#define LEVELS 13
#define PACKET_SIZE 4096

enum {
    CAPTION_MAX_LINES = 3,
    CAPTION_LINE_BYTES = 512,
};

enum phase { IDLE, STARTING, RECORDING, PROCESSING, DELIVERED, FAILED, PHASE_COUNT };

struct status {
    enum phase phase;
    float levels[LEVELS];
    char caption[PACKET_SIZE];
};

struct caption_line {
    uint32_t start;
    uint32_t length;
    float width;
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
    bool caption_multiline;
    float caption_appear_from;
    double caption_at;
    float caption_width, caption_target_width;
    float caption_height, caption_target_height;
    char caption_lines[CAPTION_MAX_LINES][CAPTION_LINE_BYTES];
    uint32_t caption_line_count;
    uint32_t caption_total_lines;
    char caption_roll_line[CAPTION_LINE_BYTES];
    float caption_roll_offset;
    float caption_roll_step;
};

struct drawing {
    umber_command commands[48];
    uint32_t count;
    int32_t clip[4];
    char caption[PACKET_SIZE];
    char fitted[PACKET_SIZE + 3];
    float caption_scale;
    int caption_max_lines;
    bool caption_multiline;
    struct caption_line lines[CAPTION_MAX_LINES];
    uint32_t line_count;
    uint32_t total_lines;
    float line_height;
    umber_extent extent;
    char roll_text[CAPTION_LINE_BYTES];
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
