#ifndef DEPOSE_INDICATOR_CLIENT_H
#define DEPOSE_INDICATOR_CLIENT_H

#include "draw.h"

#include <umber.h>

enum { MAX_FACES = 12 };

struct update {
    struct status status;
    double hide_at;
};

enum { STATUS_CHANGED = 1, THEME_CHANGED = 2 };
enum { RENDER_OK = 0, RENDER_FAILED = 1, RENDER_WAIT_SHOW = 2 };

double seconds(void);
int receive(int channel, struct update *update, struct theme *theme, unsigned limit);
int render(int channel, int parent, struct update update, struct theme *theme, const umber_face *faces, int face_count);
int render_resident(int channel, int parent, const struct update *initial, struct theme *theme,
                    const umber_face *faces, int face_count);

#endif
