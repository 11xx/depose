#ifndef UMBER_PICKER_H
#define UMBER_PICKER_H

#include <stdbool.h>
#include <stdint.h>
#include <umber.h>

struct umber_picker_box {
    float x, y, w, h;
};

enum umber_picker_drag { PICKER_RELEASED, PICKER_SV, PICKER_HUE, PICKER_ALPHA };

struct umber_picker {
    float hue, saturation, value, alpha;
    struct umber_picker_box sv, hue_bar, alpha_bar, readout;
    float scale_x, scale_y, origin_x, origin_y;
    umber_rect sv_px, hue_bar_px, alpha_bar_px;
    bool opacity;
    enum umber_picker_drag drag;
    char label[16];
};

enum { UMBER_PICKER_COMMANDS = 51 };

/* Hue uses degrees, saturation and value use [0, 1], and RGB is red-low. */
void umber_rgb_to_hsv(uint32_t rgb, float *hue, float *saturation, float *value);
uint32_t umber_hsv_to_rgb(float hue, float saturation, float value);
void umber_picker_set_transform(struct umber_picker *picker, float scale_x, float scale_y,
                                float origin_x, float origin_y);
void umber_picker_layout(struct umber_picker *picker, float x, float y, float w, float h, bool opacity);
bool umber_picker_pointer_down(struct umber_picker *picker, float px, float py);
bool umber_picker_pointer_move(struct umber_picker *picker, float px, float py);
void umber_picker_pointer_up(struct umber_picker *picker);
/* Appends at most UMBER_PICKER_COMMANDS commands. The caller owns the buffer. */
uint32_t umber_picker_draw(struct umber_picker *picker, umber_command *commands, uint32_t text);

#endif
