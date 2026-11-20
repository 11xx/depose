#ifndef DEPOSE_INDICATOR_DRAW_H
#define DEPOSE_INDICATOR_DRAW_H

#include <cairo.h>

#define WIDTH 420
#define HEIGHT 80
#define LEVELS 13
#define PACKET_SIZE 4096

enum phase { IDLE, STARTING, RECORDING, PROCESSING, DELIVERED, FAILED };

struct status {
    enum phase phase;
    double levels[LEVELS];
    char caption[PACKET_SIZE];
};

void draw(cairo_t *ctx, const struct status *status, double seconds);
void draw_caption(cairo_t *ctx, const char *text);

#endif
