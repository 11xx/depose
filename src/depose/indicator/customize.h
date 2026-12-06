#ifndef DEPOSE_INDICATOR_CUSTOMIZE_H
#define DEPOSE_INDICATOR_CUSTOMIZE_H

#include <stdbool.h>
#include <stdint.h>
#include <umber.h>

enum { STUDIO_WIDTH = 760, STUDIO_HEIGHT = 600 };

enum studio_cursor {
    STUDIO_CURSOR_DEFAULT,
    STUDIO_CURSOR_POINTER,
    STUDIO_CURSOR_CROSSHAIR,
    STUDIO_CURSOR_GRAB,
    STUDIO_CURSOR_GRABBING,
};

struct studio_window_spec {
    const char *app_id;
    const char *title;
    const char *label;
    int width;
    int height;
    int min_width;
    int min_height;
};

struct studio;

struct studio_window_spec studio_spec(const struct studio *studio);
double studio_now(void);
bool studio_running(const struct studio *studio);
bool studio_animate(const struct studio *studio, double now);
void studio_key(struct studio *studio, uint32_t key, bool shift);
bool studio_pointer(struct studio *studio, float x, float y, int button);
bool studio_pointer_leave(struct studio *studio);
bool studio_scroll(struct studio *studio, float delta);
enum studio_cursor studio_cursor(const struct studio *studio);
umber_frame studio_frame(struct studio *studio, umber *graphics, int w, int h,
                         float display_scale, double now);
umber *studio_graphics(umber_backend *backend, char *why, size_t capacity);
int studio_window(struct studio *studio);

#endif
