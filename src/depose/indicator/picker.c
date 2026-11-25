#include "picker.h"

#include <math.h>
#include <stdio.h>

static float unit(float value) {
    return fminf(1, fmaxf(0, value));
}

void umber_rgb_to_hsv(uint32_t rgb, float *hue, float *saturation, float *value) {
    float r = (rgb & 255) / 255.f, g = (rgb >> 8 & 255) / 255.f, b = (rgb >> 16 & 255) / 255.f;
    float high = fmaxf(r, fmaxf(g, b)), low = fminf(r, fminf(g, b)), delta = high - low;
    *value = high;
    *saturation = high ? delta / high : 0;
    if (!delta)
        *hue = 0;
    else if (high == r)
        *hue = 60 * (g - b) / delta;
    else if (high == g)
        *hue = 60 * (2 + (b - r) / delta);
    else
        *hue = 60 * (4 + (r - g) / delta);
    if (*hue < 0)
        *hue += 360;
}

uint32_t umber_hsv_to_rgb(float hue, float saturation, float value) {
    float sector = fmodf(hue, 360) / 60;
    if (sector < 0)
        sector += 6;
    float chroma = unit(saturation) * unit(value), low = unit(value) - chroma;
    float middle = chroma * (1 - fabsf(fmodf(sector, 2) - 1));
    float r = 0, g = 0, b = 0;
    switch ((int)sector) {
    case 0: r = chroma; g = middle; break;
    case 1: r = middle; g = chroma; break;
    case 2: g = chroma; b = middle; break;
    case 3: g = middle; b = chroma; break;
    case 4: r = middle; b = chroma; break;
    case 5: r = chroma; b = middle; break;
    }
    return (uint32_t)lroundf(255 * (r + low)) | (uint32_t)lroundf(255 * (g + low)) << 8 |
           (uint32_t)lroundf(255 * (b + low)) << 16;
}

void umber_picker_layout(struct umber_picker *p, float x, float y, float w, float h, bool opacity) {
    float field_h = fmaxf(1, h - (opacity ? 80 : 56));
    p->sv = (struct umber_picker_box){x, y, fmaxf(1, w), field_h};
    p->hue_bar = (struct umber_picker_box){x, y + field_h + 10, w, 14};
    p->alpha_bar = (struct umber_picker_box){x, y + field_h + 34, w, 14};
    p->readout = (struct umber_picker_box){x, y + field_h + (opacity ? 58 : 34), w, 22};
    p->opacity = opacity;
}

static bool contains(struct umber_picker_box b, float x, float y) {
    return x >= b.x && x <= b.x + b.w && y >= b.y && y <= b.y + b.h;
}

static bool contains_bar(struct umber_picker_box b, float x, float y) {
    return x >= b.x - 7 && x <= b.x + b.w + 7 && y >= b.y - 3 && y <= b.y + b.h + 3;
}

bool umber_picker_pointer_move(struct umber_picker *p, float x, float y) {
    switch (p->drag) {
    case PICKER_RELEASED:
        return false;
    case PICKER_SV:
        p->saturation = unit((x - p->sv.x) / p->sv.w);
        p->value = 1 - unit((y - p->sv.y) / p->sv.h);
        break;
    case PICKER_HUE:
        p->hue = 360 * unit((x - p->hue_bar.x) / p->hue_bar.w);
        break;
    case PICKER_ALPHA:
        p->alpha = unit((x - p->alpha_bar.x) / p->alpha_bar.w);
        break;
    }
    return true;
}

bool umber_picker_pointer_down(struct umber_picker *p, float x, float y) {
    if (contains(p->sv, x, y))
        p->drag = PICKER_SV;
    else if (contains_bar(p->hue_bar, x, y))
        p->drag = PICKER_HUE;
    else if (p->opacity && contains_bar(p->alpha_bar, x, y))
        p->drag = PICKER_ALPHA;
    else
        p->drag = PICKER_RELEASED;
    return umber_picker_pointer_move(p, x, y);
}

void umber_picker_pointer_up(struct umber_picker *p) {
    p->drag = PICKER_RELEASED;
}

static umber_command box(uint16_t kind, struct umber_picker_box b, uint32_t color) {
    return (umber_command){.kind = kind, .x = b.x, .y = b.y, .w = b.w, .h = b.h, .colour = color};
}

static void gradient(umber_command *c, struct umber_picker_box b, uint32_t from, uint32_t to, float angle) {
    *c = box(UMBER_GRADIENT, b, from);
    c->colour2 = to;
    c->p[0] = angle;
}

static void ring(umber_command *c, float x, float y, float h) {
    for (int i = 0; i < 2; i++) {
        float size = h - 2 * i;
        c[i] = box(UMBER_BORDER, (struct umber_picker_box){x - size / 2, y - size / 2, size, size},
                   i ? 0xffffffff : 0xff171717);
        for (int corner = 0; corner < 4; corner++)
            c[i].radii[corner] = size / 2;
        c[i].p[0] = 1.5f;
    }
}

static void handle(umber_command *c, struct umber_picker_box b, float value) {
    ring(c, b.x + value * b.w, b.y + b.h / 2, b.h + 4);
}

uint32_t umber_picker_draw(struct umber_picker *p, umber_command *commands, uint32_t text) {
    uint32_t hue = umber_hsv_to_rgb(p->hue, 1, 1);
    uint32_t rgb = umber_hsv_to_rgb(p->hue, p->saturation, p->value);
    umber_command *c = commands;
    *c++ = box(UMBER_FILL, p->sv, hue | 0xff000000);
    gradient(c++, p->sv, 0xffffffff, 0x00ffffff, 0);
    gradient(c++, p->sv, 0, 0xff000000, 90);
    ring(c, p->sv.x + p->saturation * p->sv.w, p->sv.y + (1 - p->value) * p->sv.h, 14);
    c += 2;
    struct umber_picker_box segment = p->hue_bar;
    segment.w /= 6;
    for (int i = 0; i < 6; i++) {
        segment.x = p->hue_bar.x + segment.w * i;
        gradient(c++, segment, 0xff000000 | umber_hsv_to_rgb(60 * i, 1, 1),
                 0xff000000 | umber_hsv_to_rgb(60 * (i + 1), 1, 1), 0);
    }
    handle(c, p->hue_bar, p->hue / 360);
    c += 2;
    if (p->opacity) {
        struct umber_picker_box tile = p->alpha_bar;
        tile.w /= 16;
        tile.h /= 2;
        for (int row = 0; row < 2; row++) {
            tile.y = p->alpha_bar.y + tile.h * row;
            for (int column = 0; column < 16; column++) {
                tile.x = p->alpha_bar.x + tile.w * column;
                *c++ = box(UMBER_FILL, tile, (row + column) % 2 ? 0xffdfdfdf : 0xffa8a8a8);
            }
        }
        gradient(c++, p->alpha_bar, rgb, rgb | 0xff000000, 0);
        handle(c, p->alpha_bar, p->alpha);
        c += 2;
    }

    struct umber_picker_box swatch = p->readout;
    swatch.w = 22;
    umber_command fill = box(UMBER_FILL, swatch, rgb | 0xff000000);
    umber_command outline = box(UMBER_BORDER, swatch, 0x55808080);
    for (int corner = 0; corner < 4; corner++)
        fill.radii[corner] = outline.radii[corner] = 4;
    outline.p[0] = 1;
    *c++ = fill;
    *c++ = outline;
    struct umber_picker_box label = p->readout;
    label.x += 32;
    label.w -= 32;
    unsigned hex = (rgb & 255) << 16 | (rgb & 0xff00) | (rgb >> 16);
    int length = p->opacity ? snprintf(p->label, sizeof(p->label), "#%06X  %u%%", hex,
                                      (unsigned)lroundf(p->alpha * 100)) :
                              snprintf(p->label, sizeof(p->label), "#%06X", hex);
    *c = box(UMBER_TEXT, label, text);
    c->text = p->label;
    c->length = length;
    c->p[0] = 13;
    c->p[1] = 400;
    return (uint32_t)(c + 1 - commands);
}
