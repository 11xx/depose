#include "theme.h"

#include <json-c/json.h>
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

#define RGB(hex) (((hex) & 0xff) << 16 | ((hex) & 0xff00) | ((hex) >> 16))

struct theme theme_default_dark(void) {
    return (struct theme){
        .surface = RGB(0x111216), .caption_surface = RGB(0x111216),
        .text = RGB(0xffffff), .glyph = RGB(0xf5f7fa), .rim_idle = RGB(0xffffff),
        .rim_processing = RGB(0xcae1ff), .rim_delivered = RGB(0x5ce0a0), .rim_failed = RGB(0xff6b6b),
        .delivered_glyph = RGB(0x6ce8ac), .failed_glyph = RGB(0xff7a7a),
        .surface_alpha = .94f, .caption_alpha = .92f, .sheen_alpha = .07f,
        .bottom_margin = 104, .live_transcript_lines = 2, .shadow_blur = 14, .shadow_opacity = .40f,
    };
}

struct theme theme_default_light(void) {
    return (struct theme){
        .surface = RGB(0xf6f7f9), .caption_surface = RGB(0xffffff),
        .text = RGB(0x16181d), .glyph = RGB(0x1c1f26), .rim_idle = RGB(0x3c485e),
        .rim_processing = RGB(0x205b9c), .rim_delivered = RGB(0x18724a), .rim_failed = RGB(0xaa2942),
        .delivered_glyph = RGB(0x14643d), .failed_glyph = RGB(0xa52438),
        .surface_alpha = .94f, .caption_alpha = .94f, .sheen_alpha = .16f,
        .bottom_margin = 104, .live_transcript_lines = 2, .shadow_blur = 14, .shadow_opacity = .40f, .light = true,
    };
}

static const struct color_field {
    const char *name;
    size_t offset;
} colors[] = {
#define COLOR(field) {#field, offsetof(struct theme, field)}
    COLOR(surface), COLOR(caption_surface), COLOR(text), COLOR(glyph), COLOR(rim_idle),
    COLOR(rim_processing), COLOR(rim_delivered), COLOR(rim_failed), COLOR(delivered_glyph),
    COLOR(failed_glyph),
#undef COLOR
};

static const struct number_field {
    const char *name;
    size_t offset;
    double low, high;
} numbers[] = {
#define NUMBER(field, low, high) {#field, offsetof(struct theme, field), low, high}
    NUMBER(surface_alpha, .2, 1), NUMBER(caption_alpha, .2, 1), NUMBER(sheen_alpha, 0, .5),
    NUMBER(shadow_blur, 0, 18), NUMBER(shadow_opacity, 0, .85),
#undef NUMBER
};

static bool parse_color(struct json_object *value, uint32_t *rgb) {
    if (!json_object_is_type(value, json_type_string) || json_object_get_string_len(value) != 7)
        return false;
    const char *hex = json_object_get_string(value);
    if (*hex++ != '#')
        return false;
    uint32_t number = 0;
    for (int i = 0; i < 6; i++) {
        char ch = hex[i];
        unsigned byte;
        if (ch >= '0' && ch <= '9')
            byte = (unsigned)(ch - '0');
        else if ((ch | 32) >= 'a' && (ch | 32) <= 'f')
            byte = (unsigned)((ch | 32) - 'a' + 10);
        else
            return false;
        number = number << 4 | byte;
    }
    *rgb = RGB(number);
    return true;
}

bool theme_from_json(struct theme *theme, struct json_object *object) {
    if (!json_object_is_type(object, json_type_object))
        return false;
    struct theme candidate = *theme;
    struct json_object *value;
    for (size_t i = 0; i < sizeof(colors) / sizeof(colors[0]); i++) {
        if (json_object_object_get_ex(object, colors[i].name, &value) &&
            !parse_color(value, (uint32_t *)((char *)&candidate + colors[i].offset)))
            return false;
    }
    for (size_t i = 0; i < sizeof(numbers) / sizeof(numbers[0]); i++) {
        if (!json_object_object_get_ex(object, numbers[i].name, &value))
            continue;
        if (!json_object_is_type(value, json_type_double) && !json_object_is_type(value, json_type_int))
            return false;
        double number = json_object_get_double(value);
        if (!(number >= numbers[i].low && number <= numbers[i].high))
            return false;
        *(float *)((char *)&candidate + numbers[i].offset) = (float)number;
    }
    if (json_object_object_get_ex(object, "bottom_margin", &value)) {
        int64_t margin = json_object_get_int64(value);
        if (!json_object_is_type(value, json_type_int) || margin < 0 || margin > 400)
            return false;
        candidate.bottom_margin = (int)margin;
    }
    if (json_object_object_get_ex(object, "reduced_motion", &value)) {
        if (!json_object_is_type(value, json_type_boolean))
            return false;
        candidate.reduced_motion = json_object_get_boolean(value);
    }
    if (json_object_object_get_ex(object, "live_transcript", &value)) {
        if (!json_object_is_type(value, json_type_boolean)) {
            return false;
        }
        candidate.live_transcript = json_object_get_boolean(value);
    }
    if (json_object_object_get_ex(object, "live_transcript_lines", &value)) {
        int64_t lines = json_object_get_int64(value);
        if (!json_object_is_type(value, json_type_int) || (lines != 2 && lines != 3)) {
            return false;
        }
        candidate.live_transcript_lines = (int)lines;
    }
    if (json_object_object_get_ex(object, "scheme", &value)) {
        if (!json_object_is_type(value, json_type_string))
            return false;
        const char *scheme = json_object_get_string(value);
        if (strcmp(scheme, "dark") != 0 && strcmp(scheme, "light") != 0)
            return false;
        candidate.light = strcmp(scheme, "light") == 0;
    }
    *theme = candidate;
    return true;
}

void theme_hex(uint32_t rgb, char hex[8]) {
    snprintf(hex, 8, "#%06x", (unsigned)RGB(rgb & 0xffffff));
}

struct json_object *theme_to_json(const struct theme *theme) {
    struct json_object *object = json_object_new_object();
    json_object_object_add(object, "type", json_object_new_string("theme"));
    json_object_object_add(object, "scheme", json_object_new_string(theme->light ? "light" : "dark"));
    for (size_t i = 0; i < sizeof(colors) / sizeof(colors[0]); i++) {
        char hex[8];
        theme_hex(*(const uint32_t *)((const char *)theme + colors[i].offset), hex);
        json_object_object_add(object, colors[i].name, json_object_new_string(hex));
    }
    for (size_t i = 0; i < sizeof(numbers) / sizeof(numbers[0]); i++) {
        double value = *(const float *)((const char *)theme + numbers[i].offset);
        json_object_object_add(object, numbers[i].name, json_object_new_double(round(value * 1e6) / 1e6));
    }
    json_object_object_add(object, "bottom_margin", json_object_new_int(theme->bottom_margin));
    json_object_object_add(object, "reduced_motion", json_object_new_boolean(theme->reduced_motion));
    json_object_object_add(object, "live_transcript", json_object_new_boolean(theme->live_transcript));
    json_object_object_add(object, "live_transcript_lines",
                           json_object_new_int(theme->live_transcript_lines == 3 ? 3 : 2));
    return object;
}
