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

static float positive_scale(float value) {
    return isfinite(value) && value > 0.0f ? value : 1.0f;
}

static umber_rect snap_picker_box(const struct umber_picker *p, float x, float y, float w, float h) {
    float sx = positive_scale(p->scale_x);
    float sy = positive_scale(p->scale_y);
    umber_rect r = umber_snap_rect(x, y, w, h, sx, sy);
    if (r.w > 0.0f && r.h > 0.0f) {
        r.x += p->origin_x;
        r.y += p->origin_y;
    }
    return r;
}

static void refresh_snapped_boxes(struct umber_picker *p) {
    p->sv_px = snap_picker_box(p, p->sv.x, p->sv.y, p->sv.w, p->sv.h);
    p->hue_bar_px = snap_picker_box(p, p->hue_bar.x, p->hue_bar.y, p->hue_bar.w, p->hue_bar.h);
    p->alpha_bar_px = p->opacity
                          ? snap_picker_box(p, p->alpha_bar.x, p->alpha_bar.y, p->alpha_bar.w, p->alpha_bar.h)
                          : (umber_rect){0.0f, 0.0f, 0.0f, 0.0f};
}

void umber_picker_set_transform(struct umber_picker *p, float scale_x, float scale_y,
                                float origin_x, float origin_y) {
    p->scale_x = positive_scale(scale_x);
    p->scale_y = positive_scale(scale_y);
    p->origin_x = isfinite(origin_x) ? origin_x : 0.0f;
    p->origin_y = isfinite(origin_y) ? origin_y : 0.0f;
    refresh_snapped_boxes(p);
}

void umber_picker_layout(struct umber_picker *p, float x, float y, float w, float h, bool opacity) {
    float field_h = fmaxf(1, h - (opacity ? 80 : 56));
    p->sv = (struct umber_picker_box){x, y, fmaxf(1, w), field_h};
    p->hue_bar = (struct umber_picker_box){x, y + field_h + 10, w, 14};
    p->alpha_bar = (struct umber_picker_box){x, y + field_h + 34, w, 14};
    p->readout = (struct umber_picker_box){x, y + field_h + (opacity ? 58 : 34), w, 22};
    p->opacity = opacity;
    refresh_snapped_boxes(p);
}

static bool contains_bar(const struct umber_picker *p, struct umber_picker_box b, float px, float py) {
    umber_rect expanded = snap_picker_box(p, b.x - 7.0f, b.y - 3.0f, b.w + 14.0f, b.h + 6.0f);
    return umber_rect_contains_pixel(expanded, px, py) != 0;
}

bool umber_picker_pointer_move(struct umber_picker *p, float px, float py) {
    switch (p->drag) {
    case PICKER_RELEASED:
        return false;
    case PICKER_SV:
        if (p->sv_px.w > 0.0f && p->sv_px.h > 0.0f) {
            p->saturation = unit((px - p->sv_px.x) / p->sv_px.w);
            p->value = 1.0f - unit((py - p->sv_px.y) / p->sv_px.h);
        }
        break;
    case PICKER_HUE:
        if (p->hue_bar_px.w > 0.0f) {
            p->hue = 360.0f * unit((px - p->hue_bar_px.x) / p->hue_bar_px.w);
        }
        break;
    case PICKER_ALPHA:
        if (p->alpha_bar_px.w > 0.0f) {
            p->alpha = unit((px - p->alpha_bar_px.x) / p->alpha_bar_px.w);
        }
        break;
    }
    return true;
}

bool umber_picker_pointer_down(struct umber_picker *p, float px, float py) {
    if (umber_rect_contains_pixel(p->sv_px, px, py))
        p->drag = PICKER_SV;
    else if (contains_bar(p, p->hue_bar, px, py))
        p->drag = PICKER_HUE;
    else if (p->opacity && contains_bar(p, p->alpha_bar, px, py))
        p->drag = PICKER_ALPHA;
    else
        p->drag = PICKER_RELEASED;
    return umber_picker_pointer_move(p, px, py);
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
    for (int i = 0; i < 6; i++) {
        float x0 = p->hue_bar.x + p->hue_bar.w * ((float)i / 6.0f);
        float x1 = p->hue_bar.x + p->hue_bar.w * ((float)(i + 1) / 6.0f);
        struct umber_picker_box segment = {x0, p->hue_bar.y, x1 - x0, p->hue_bar.h};
        gradient(c++, segment, 0xff000000 | umber_hsv_to_rgb(60 * i, 1, 1),
                 0xff000000 | umber_hsv_to_rgb(60 * (i + 1), 1, 1), 0);
    }
    handle(c, p->hue_bar, p->hue / 360);
    c += 2;
    if (p->opacity) {
        for (int row = 0; row < 2; row++) {
            float y0 = p->alpha_bar.y + p->alpha_bar.h * ((float)row / 2.0f);
            float y1 = p->alpha_bar.y + p->alpha_bar.h * ((float)(row + 1) / 2.0f);
            for (int column = 0; column < 16; column++) {
                float x0 = p->alpha_bar.x + p->alpha_bar.w * ((float)column / 16.0f);
                float x1 = p->alpha_bar.x + p->alpha_bar.w * ((float)(column + 1) / 16.0f);
                struct umber_picker_box tile = {x0, y0, x1 - x0, y1 - y0};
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
