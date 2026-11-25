#ifndef DEPOSE_INDICATOR_CUSTOMIZE_H
#define DEPOSE_INDICATOR_CUSTOMIZE_H

#include <stdbool.h>
#include <stdint.h>
#include <umber.h>

enum { STUDIO_WIDTH = 760, STUDIO_HEIGHT = 600 };

struct studio;

double studio_now(void);
bool studio_running(const struct studio *studio);
bool studio_animate(const struct studio *studio, double now);
void studio_key(struct studio *studio, uint32_t key, bool shift);
bool studio_pointer(struct studio *studio, float x, float y, int button);
umber_frame studio_frame(struct studio *studio, umber *graphics, int w, int h,
                         float display_scale, double now);
umber *studio_graphics(umber_backend *backend, char *why, size_t capacity);
int studio_window(struct studio *studio);

#endif
