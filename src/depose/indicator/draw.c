#include <math.h>
#include <pango/pangocairo.h>

#include "draw.h"

static const double pi = 3.141592653589793;

static void capsule(cairo_t *ctx, double x, double y, double width, double height) {
    double radius = height / 2;
    cairo_new_sub_path(ctx);
    cairo_arc(ctx, x + width - radius, y + radius, radius, -pi / 2, pi / 2);
    cairo_arc(ctx, x + radius, y + radius, radius, pi / 2, 3 * pi / 2);
    cairo_close_path(ctx);
}

void draw_caption(cairo_t *ctx, const char *text) {
    PangoLayout *layout = pango_cairo_create_layout(ctx);
    PangoFontDescription *font = pango_font_description_from_string("Sans 10");
    pango_layout_set_font_description(layout, font);
    pango_font_description_free(font);
    pango_layout_set_width(layout, (WIDTH - 24) * PANGO_SCALE);
    pango_layout_set_ellipsize(layout, PANGO_ELLIPSIZE_START);
    pango_layout_set_single_paragraph_mode(layout, TRUE);
    pango_layout_set_text(layout, text, -1);
    int width, height;
    pango_layout_get_pixel_size(layout, &width, &height);
    double x = (WIDTH - width) / 2.;
    cairo_set_source_rgba(ctx, .03, .03, .03, .94);
    capsule(ctx, x - 9, 4, fmax(width + 18, 26), 26);
    cairo_fill(ctx);
    cairo_set_source_rgb(ctx, 1, 1, 1);
    cairo_move_to(ctx, x, 4 + (26 - height) / 2.);
    pango_cairo_show_layout(ctx, layout);
    g_object_unref(layout);
}

void draw(cairo_t *ctx, const struct status *status, double seconds) {
    cairo_set_operator(ctx, CAIRO_OPERATOR_CLEAR);
    cairo_paint(ctx);
    cairo_set_operator(ctx, CAIRO_OPERATOR_OVER);

    const double x = (WIDTH - 126) / 2., y = HEIGHT - 43;
    const double middle = WIDTH / 2., center = y + 21;
    cairo_set_source_rgba(ctx, .035, .035, .035, .96);
    capsule(ctx, x, y, 126, 42);
    cairo_fill_preserve(ctx);
    cairo_set_line_width(ctx, 1);
    cairo_set_source_rgba(ctx, 1, 1, 1, .30);
    cairo_stroke(ctx);
    cairo_set_source_rgb(ctx, .97, .97, .97);

    switch (status->phase) {
    case STARTING:
        cairo_set_line_width(ctx, 2);
        cairo_arc(ctx, middle, center, 6, 0, 2 * pi);
        cairo_stroke(ctx);
        break;
    case RECORDING:
        cairo_set_line_width(ctx, 3);
        cairo_set_line_cap(ctx, CAIRO_LINE_CAP_ROUND);
        for (int i = 0; i < LEVELS; i++) {
            double half = fmin(11, 1.5 + 10 * sqrt(status->levels[i]));
            double pos = x + 27 + 6 * i;
            cairo_move_to(ctx, pos, center - half + 1);
            cairo_line_to(ctx, pos, center + half - 1);
            cairo_stroke(ctx);
        }
        break;
    case PROCESSING:
        for (int i = 0; i < 3; i++) {
            double radius = 2.5 + (1 + sin(seconds * 6 - i * 1.2)) * .8;
            cairo_arc(ctx, middle + (i - 1) * 10, center, radius, 0, 2 * pi);
            cairo_fill(ctx);
        }
        break;
    case DELIVERED:
        cairo_set_line_width(ctx, 2.5);
        cairo_move_to(ctx, middle - 8, center);
        cairo_rel_line_to(ctx, 5, 5);
        cairo_rel_line_to(ctx, 11, -12);
        cairo_stroke(ctx);
        break;
    case FAILED:
        cairo_set_line_width(ctx, 2.5);
        cairo_move_to(ctx, middle, center - 9);
        cairo_rel_line_to(ctx, 0, 10);
        cairo_stroke(ctx);
        cairo_arc(ctx, middle, center + 7, 1.6, 0, 2 * pi);
        cairo_fill(ctx);
        break;
    case IDLE:
        break;
    }
}
