#ifndef DEPOSE_INDICATOR_CLIENT_H
#define DEPOSE_INDICATOR_CLIENT_H

#include "draw.h"

struct font {
    char path[4096];
    long index;
};

struct update {
    struct status status;
    double hide_at;
};

double seconds(void);
int receive(int channel, struct update *update, unsigned limit);
int render(int channel, int parent, struct update update, const struct font *font);

#endif
