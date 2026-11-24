#ifndef DEPOSE_INDICATOR_CLIENT_H
#define DEPOSE_INDICATOR_CLIENT_H

#include "draw.h"

#include <umber.h>

enum { MAX_FACES = 12 };

struct update {
    struct status status;
    double hide_at;
};

double seconds(void);
int receive(int channel, struct update *update, unsigned limit);
int render(int channel, int parent, struct update update, const umber_face *faces, int face_count);

#endif
