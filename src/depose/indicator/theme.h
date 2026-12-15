#ifndef DEPOSE_INDICATOR_THEME_H
#define DEPOSE_INDICATOR_THEME_H

#include <stdbool.h>
#include <stdint.h>

struct json_object;

struct theme {
    uint32_t surface, caption_surface, text, glyph;
    uint32_t rim_idle, rim_processing, rim_delivered, rim_failed;
    uint32_t delivered_glyph, failed_glyph;
    float surface_alpha, caption_alpha, sheen_alpha;
    float shadow_blur, shadow_opacity;
    int bottom_margin;
    int live_transcript_lines;
    bool reduced_motion, live_transcript, light;
};

struct theme theme_default_dark(void);
struct theme theme_default_light(void);
bool theme_from_json(struct theme *theme, struct json_object *object);
struct json_object *theme_to_json(const struct theme *theme);
void theme_hex(uint32_t rgb, char hex[8]);

#endif
