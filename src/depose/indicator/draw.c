#include "draw.h"

#include <math.h>
#include <string.h>

static const double show_time = .140, hide_time = .120, blend_time = .100;
static const double caption_show_time = .180, caption_hide_time = .180;
static const float middle = WIDTH / 2.f, center = HEIGHT - 60.f;
static const float pill_y = HEIGHT - 82.f, pill_w = 132.f, pill_h = 44.f;
static const float caption_bottom = HEIGHT - 94.f, caption_h = 28.f;
static const float caption_max_radius = 14.f, caption_top_margin = 20.f;
static const float caption_max_width = WIDTH - 40.f, caption_text_max = WIDTH - 60.f;
static const float caption_width_tau = .055f, caption_width_epsilon = .25f;
static const float caption_roll_tau = .055f, caption_roll_epsilon = .25f;

static float clamp(float value, float min, float max) {
    return fminf(max, fmaxf(min, value));
}

static float progress(double now, double start, double duration) {
    return clamp((float)((now - start) / duration), 0, 1);
}

static float cube(float x) {
    return x * x * x;
}

static void clear_caption_layout(struct motion *motion) {
    motion->caption_multiline = false;
    motion->caption_width = 0;
    motion->caption_target_width = 0;
    motion->caption_height = 0;
    motion->caption_target_height = 0;
    motion->caption_line_count = 0;
    motion->caption_total_lines = 0;
    motion->caption_roll_offset = 0;
    motion->caption_roll_step = 0;
    motion->caption_roll_line[0] = '\0';
}

float motion_appear(const struct motion *motion, double now) {
    if (motion->visible) {
        float t = 1 - progress(now, motion->visibility_at, show_time);
        return 1 - (1 - motion->appear_from) * cube(t);
    }
    return motion->appear_from * (1 - cube(progress(now, motion->visibility_at, hide_time)));
}

float motion_caption_appear(const struct motion *motion, double now) {
    if (motion->caption_visible) {
        float t = 1 - progress(now, motion->caption_at, caption_show_time);
        return 1 - (1 - motion->caption_appear_from) * t * t;
    }
    float u = progress(now, motion->caption_at, caption_hide_time);
    return motion->caption_appear_from * (1 - u * u * (3 - 2 * u));
}

void motion_show(struct motion *motion, enum phase phase, double now) {
    *motion = (struct motion){
        .phase = phase, .visible = true, .phase_at = now, .visibility_at = now, .last_frame = now,
    };
    motion->from[phase] = 1;
}

void motion_visible(struct motion *motion, bool visible, double now) {
    if (motion->visible != visible) {
        motion->appear_from = motion_appear(motion, now);
        motion->visibility_at = now;
        motion->visible = visible;
    }
}

double motion_hide_deadline(const struct motion *motion) {
    return motion->visible ? 0 : motion->visibility_at + hide_time;
}

static float phase_alpha(const struct motion *motion, enum phase phase, double now) {
    float mix = progress(now, motion->phase_at, blend_time);
    return motion->from[phase] * (1 - mix) + (motion->phase == phase ? mix : 0);
}

void motion_phase(struct motion *motion, enum phase phase, double now) {
    if (motion->phase == phase || phase == IDLE) {
        return;
    }
    for (enum phase p = STARTING; p < PHASE_COUNT; p++) {
        motion->from[p] = phase_alpha(motion, p, now);
    }
    if (motion->phase == RECORDING && phase != RECORDING) {
        motion->caption_roll_offset = 0;
        motion->caption_roll_line[0] = '\0';
    }
    motion->phase = phase;
    motion->phase_at = now;
}

static bool caption_width_animating(const struct motion *motion) {
    return motion->caption_width > 0 && motion->caption_target_width > 0 &&
           fabsf(motion->caption_target_width - motion->caption_width) >= caption_width_epsilon;
}

static bool caption_height_animating(const struct motion *motion) {
    return motion->caption_height > 0 && motion->caption_target_height > 0 &&
           fabsf(motion->caption_target_height - motion->caption_height) >= caption_width_epsilon;
}

static bool caption_roll_animating(const struct motion *motion) {
    return motion->caption_roll_offset >= caption_roll_epsilon;
}

static void step_reduced_motion(struct motion *motion, const struct status *status, double now) {
    motion->last_frame = now;
    motion->appear_from = motion->visible ? 1 : 0;
    memset(motion->from, 0, sizeof(motion->from));
    motion->from[motion->phase] = 1;
    memcpy(motion->caption, status->caption, strlen(status->caption) + 1);
    motion->caption_visible = status->caption[0] != '\0';
    motion->caption_appear_from = motion->caption_visible ? 1 : 0;
    motion->caption_roll_offset = 0;
    motion->caption_roll_line[0] = '\0';
    if (motion->caption_visible) {
        bool multiline = status->phase == RECORDING;
        if (motion->caption_multiline != multiline) {
            motion->caption_line_count = 0;
            motion->caption_total_lines = 0;
        }
        motion->caption_multiline = multiline;
    } else {
        clear_caption_layout(motion);
    }
    for (int i = 0; i < LEVELS; i++) {
        motion->bars[i] = sqrtf(status->levels[i]);
    }
}

void motion_step(struct motion *motion, const struct status *status, double now,
                 const struct theme *theme) {
    if (theme && theme->reduced_motion) {
        step_reduced_motion(motion, status, now);
        return;
    }
    float dt = clamp((float)(now - motion->last_frame), 0, .05f);
    motion->last_frame = now;

    if (status->caption[0]) {
        bool multiline = status->phase == RECORDING;
        if (motion->caption_multiline != multiline) {
            motion->caption_line_count = 0;
            motion->caption_total_lines = 0;
            motion->caption_roll_offset = 0;
            motion->caption_roll_line[0] = '\0';
            motion->caption_multiline = multiline;
        }
        if (strcmp(motion->caption, status->caption) != 0) {
            memcpy(motion->caption, status->caption, strlen(status->caption) + 1);
        }
        if (!motion->caption_visible) {
            if (now == motion->visibility_at && motion->visible) {
                motion->caption_appear_from = 1;
                motion->caption_at = now;
            } else {
                motion->caption_appear_from = motion_caption_appear(motion, now);
                motion->caption_at = now;
            }
            motion->caption_visible = true;
        }
    } else if (motion->caption_visible) {
        motion->caption_appear_from = motion_caption_appear(motion, now);
        motion->caption_at = now;
        motion->caption_visible = false;
    } else if (motion->caption[0] && motion_caption_appear(motion, now) <= 0) {
        motion->caption[0] = '\0';
        clear_caption_layout(motion);
    }

    if (caption_width_animating(motion)) {
        float delta = motion->caption_target_width - motion->caption_width;
        motion->caption_width += delta * -expm1f(-dt / caption_width_tau);
        if (fabsf(motion->caption_target_width - motion->caption_width) < caption_width_epsilon) {
            motion->caption_width = motion->caption_target_width;
        }
    }
    if (caption_height_animating(motion)) {
        float delta = motion->caption_target_height - motion->caption_height;
        motion->caption_height += delta * -expm1f(-dt / caption_width_tau);
        if (fabsf(motion->caption_target_height - motion->caption_height) < caption_width_epsilon) {
            motion->caption_height = motion->caption_target_height;
        }
    }
    if (caption_roll_animating(motion)) {
        motion->caption_roll_offset *= expf(-dt / caption_roll_tau);
        if (motion->caption_roll_offset < caption_roll_epsilon) {
            motion->caption_roll_offset = 0;
            motion->caption_roll_line[0] = '\0';
        }
    }

    if (status->phase != RECORDING) {
        return;
    }
    for (int i = 0; i < LEVELS; i++) {
        float target = sqrtf(status->levels[i]);
        float delta = target - motion->bars[i];
        float tau = delta > 0 ? .045f : .14f;
        motion->bars[i] += delta * -expm1f(-dt / tau);
        if (fabsf(target - motion->bars[i]) < .001f) {
            motion->bars[i] = target;
        }
    }
}

bool motion_animated(const struct motion *motion, const struct status *status, double now,
                     const struct theme *theme) {
    if (theme && theme->reduced_motion) {
        return false;
    }
    if (!motion->visible) {
        return now < motion_hide_deadline(motion);
    }
    if (now < motion->visibility_at + show_time) {
        return true;
    }
    if (motion->caption_visible && motion->caption_appear_from < 1 &&
        now < motion->caption_at + caption_show_time) {
        return true;
    }
    if (!motion->caption_visible && motion->caption[0] &&
        now < motion->caption_at + caption_hide_time) {
        return true;
    }
    if (caption_width_animating(motion) || caption_height_animating(motion) || caption_roll_animating(motion)) {
        return true;
    }
    switch (motion->phase) {
    case STARTING:
    case PROCESSING:
        return true;
    case RECORDING:
        for (int i = 0; i < LEVELS; i++) {
            if (motion->bars[i] != sqrtf(status->levels[i])) {
                return true;
            }
        }
        return now < motion->phase_at + blend_time;
    case DELIVERED:
        return now < motion->phase_at + .140;
    case FAILED:
        return now < motion->phase_at + .180;
    case IDLE:
    case PHASE_COUNT:
        return false;
    }
    return false;
}

struct paint {
    struct drawing *drawing;
    float scale, x_offset, y_offset, alpha;
};

static uint32_t rgba(unsigned r, unsigned g, unsigned b, float a) {
    return r | g << 8 | b << 16 | (uint32_t)lroundf(255 * a) << 24;
}

static umber_command *box(struct paint *paint, umber_kind kind, float x, float y,
                          float w, float h, float radius, uint32_t rgb, float alpha) {
    float s = paint->scale;
    float r = radius * s;
    umber_command *c = &paint->drawing->commands[paint->drawing->count++];
    *c = (umber_command){
        .kind = kind, .x = (x - middle) * s + paint->x_offset, .y = (y - center) * s + paint->y_offset,
        .w = w * s, .h = h * s, .radii = {r, r, r, r},
        .colour = rgb | (uint32_t)lroundf(255 * paint->alpha * alpha) << 24,
    };
    return c;
}

static void fill(struct paint *p, float x, float y, float w, float h, float r,
                 uint32_t rgb, float alpha) {
    box(p, UMBER_FILL, x, y, w, h, r, rgb, alpha);
}

static void rounded_shadow(struct paint *p, float x, float y, float w, float h, float radius,
                           float dy, float blur, float alpha, bool light) {
    uint32_t color = light ? 0x74614e : 0;
    box(p, UMBER_SHADOW, x, y + dy, w, h, radius, color, alpha)->p[0] = blur * p->scale;
}

static void rounded_border(struct paint *p, float x, float y, float w, float h, float radius, uint32_t colour) {
    box(p, UMBER_BORDER, x, y, w, h, radius, colour & 0xffffff, (colour >> 24) / 255.f)->p[0] = p->scale;
}

static float recording_energy(const struct motion *motion) {
    float sum = 0;
    for (int i = 0; i < LEVELS; i++) {
        sum += motion->bars[i];
    }
    return clamp(sum / LEVELS, 0, 1);
}

static uint32_t rim(const struct motion *motion, double now, const struct theme *theme) {
    const float recording_alpha = .16f + .18f * recording_energy(motion);
    const uint32_t colours[PHASE_COUNT] = {
        [STARTING] = theme->rim_idle, [RECORDING] = theme->rim_idle,
        [PROCESSING] = theme->rim_processing, [DELIVERED] = theme->rim_delivered,
        [FAILED] = theme->rim_failed,
    };
    const float opacity[PHASE_COUNT] = {
        [STARTING] = .16f, [RECORDING] = recording_alpha, [PROCESSING] = .27f,
        [DELIVERED] = .35f, [FAILED] = .38f,
    };
    float channels[4] = {0};
    for (enum phase phase = STARTING; phase < PHASE_COUNT; phase++) {
        float a = theme->reduced_motion ? (phase == motion->phase) : phase_alpha(motion, phase, now);
        for (int i = 0; i < 3; i++) {
            channels[i] += a * ((colours[phase] >> (i * 8)) & 255);
        }
        channels[3] += a * opacity[phase];
    }
    return rgba(lroundf(channels[0]), lroundf(channels[1]), lroundf(channels[2]), channels[3]);
}

static void stroke(struct paint *p, float x, float y, float length, float h, float angle, uint32_t rgb) {
    umber_command *turn = box(p, UMBER_TURN, x - length / 2, y - h / 2, length, h, 0, 0, 0);
    turn->p[0] = angle;
    turn->ref = 1;
    fill(p, x - length / 2, y - h / 2, length, h, h / 2, rgb, 1);
}

static void glyph(struct paint p, const struct motion *motion, enum phase phase, double now,
                  const struct theme *theme) {
    float alpha = theme->reduced_motion ? (phase == motion->phase) : phase_alpha(motion, phase, now);
    if (alpha <= 0) {
        return;
    }
    p.alpha *= alpha;
    double age = !theme->reduced_motion && phase == motion->phase ? now - motion->phase_at : 1;
    const uint32_t rgb = theme->glyph;
    switch (phase) {
    case STARTING: {
        umber_command *arc = box(&p, UMBER_ARC, middle - 7.5f, center - 7.5f, 15, 15, 0, rgb, .88f);
        arc->p[0] = 2 * p.scale;
        arc->p[1] = theme->reduced_motion ? 0 : (float)fmod(now * 1.25, 1);
        arc->p[2] = .72f;
        break;
    }
    case RECORDING:
        for (int i = 0; i < LEVELS; i++) {
            float bar = motion->bars[i], half = 2 + 11.5f * bar;
            float x = middle + (i - LEVELS / 2) * 6.2f - 1.6f;
            fill(&p, x, center - half, 3.2f, 2 * half, 1.6f, rgb, .55f + .45f * bar);
        }
        break;
    case PROCESSING:
        for (int i = 0; i < 3; i++) {
            float wave = theme->reduced_motion ? 0 : (float)sin(now * 5.5 - i * 1.1);
            float r = 2.6f + .6f * wave;
            fill(&p, middle + (i - 1) * 11 - r, center - 2 * wave - r, 2 * r, 2 * r, r,
                 rgb, .75f + .25f * wave);
        }
        break;
    case DELIVERED: {
        float pop = 1 - .18f * cube(1 - clamp((float)(age / .140), 0, 1));
        stroke(&p, middle - 4.4f * pop, center + 2.2f * pop, 8.5f * pop, 2.8f * pop, 45, theme->delivered_glyph);
        stroke(&p, middle + 3.4f * pop, center - .8f * pop, 16 * pop, 2.8f * pop, -48, theme->delivered_glyph);
        break;
    }
    case FAILED: {
        float damping = 1 - clamp((float)(age / .180), 0, 1);
        float x = middle + 3 * damping * damping * (float)sin(age * 96);
        fill(&p, x - 1.5f, center - 9, 3, 11, 1.5f, theme->failed_glyph, 1);
        fill(&p, x - 1.6f, center + 5, 3.2f, 3.2f, 1.6f, theme->failed_glyph, 1);
        break;
    }
    case IDLE:
    case PHASE_COUNT:
        break;
    }
}

static bool is_space(char ch) {
    return ch == ' ' || ch == '\t';
}

static umber_extent measure_span(umber *g, const char *text, size_t len, float size) {
    return umber_measure(g, text, (uint32_t)len, size, 400, 0, 0.0f, NULL, 0);
}

static size_t fit_prefix(umber *g, const char *s, size_t n, float size, float max_w,
                         umber_extent *out_ext) {
    umber_extent full = measure_span(g, s, n, size);
    if (full.width <= max_w) {
        *out_ext = full;
        return n;
    }
    size_t lo = 0, hi = n;
    for (size_t step = 64; step < n; step *= 2) {
        size_t p = umber_grapheme_snap(s, n, step);
        if (measure_span(g, s, p, size).width > max_w) {
            hi = p;
            break;
        }
        lo = p;
    }
    while (lo < hi) {
        size_t p = umber_grapheme_snap(s, n, (lo + hi) / 2);
        if (p == lo) {
            p = umber_grapheme_next(s, n, lo);
        }
        if (p >= hi) {
            break;
        }
        if (measure_span(g, s, p, size).width <= max_w) {
            lo = p;
        } else {
            hi = p;
        }
    }
    if (lo == 0 && n > 0) {
        lo = umber_grapheme_next(s, n, 0);
    }
    *out_ext = measure_span(g, s, lo, size);
    return lo;
}

static void wrap_live_caption(umber *g, const char *text, size_t length, float size, float scale,
                              int max_lines, struct drawing *d) {
    d->line_count = 0;
    d->total_lines = 0;
    d->line_height = 16.0f;
    if (!g || !length) {
        return;
    }
    const float max_w = caption_text_max * scale;
    struct caption_line ring[4] = {0};
    uint32_t total = 0;
    size_t pos = 0;
    while (pos < length && is_space(text[pos])) {
        pos++;
    }
    while (pos < length) {
        size_t rem = length - pos;
        umber_extent ext = {0};
        size_t fit = fit_prefix(g, text + pos, rem, size, max_w, &ext);
        size_t line_len = fit;
        size_t next = pos + fit;
        if (fit < rem && !is_space(text[pos + fit])) {
            size_t cut = fit;
            while (cut > 0 && !(is_space(text[pos + cut - 1]) &&
                                umber_grapheme_snap(text + pos, rem, cut) == cut)) {
                cut--;
            }
            if (cut > 0) {
                line_len = cut;
                next = pos + cut;
            }
        }
        while (line_len > 0 && is_space(text[pos + line_len - 1])) {
            line_len--;
        }
        if (line_len == 0) {
            line_len = fit;
            next = pos + fit;
        }
        if (line_len != fit) {
            ext = measure_span(g, text + pos, line_len, size);
        }
        if (ext.line > 0.0f) {
            d->line_height = ext.line / scale;
        }
        ring[total % 4] = (struct caption_line){
            .start = (uint32_t)pos,
            .length = (uint32_t)line_len,
            .width = ext.width / scale,
        };
        total++;
        pos = next;
        while (pos < length && is_space(text[pos])) {
            pos++;
        }
    }
    uint32_t keep = total < (uint32_t)max_lines ? total : (uint32_t)max_lines;
    for (uint32_t i = 0; i < keep; i++) {
        d->lines[i] = ring[(total - keep + i) % 4];
    }
    d->line_count = keep;
    d->total_lines = total;
}

static void copy_line_text(char dst[CAPTION_LINE_BYTES], const char *src, uint32_t len) {
    size_t n = len < CAPTION_LINE_BYTES - 1 ? len : CAPTION_LINE_BYTES - 1;
    while (n > 0 && ((unsigned char)src[n] & 0xc0u) == 0x80u) {
        n--;
    }
    if (n > 0) {
        memcpy(dst, src, n);
    }
    dst[n] = '\0';
}

static bool lines_match(const char *a, const char *b) {
    if (!a[0] || !b[0]) {
        return false;
    }
    if (strcmp(a, b) == 0) {
        return true;
    }
    size_t la = strlen(a), lb = strlen(b);
    size_t min_len = la < lb ? la : lb;
    size_t common = 0;
    while (common < min_len && a[common] == b[common]) {
        common++;
    }
    if (common == min_len && (common >= 4 || a[common] == ' ' || b[common] == ' ')) {
        return true;
    }
    return common >= 8 && common * 2 >= min_len;
}

static void update_roll_state(struct motion *motion, const struct drawing *d, int max_lines,
                              float line_step, bool reduced_motion) {
    char next_lines[CAPTION_MAX_LINES][CAPTION_LINE_BYTES];
    bool same = d->line_count == motion->caption_line_count;
    for (uint32_t i = 0; i < d->line_count; i++) {
        copy_line_text(next_lines[i], d->caption + d->lines[i].start, d->lines[i].length);
        if (same && strcmp(next_lines[i], motion->caption_lines[i]) != 0) {
            same = false;
        }
    }
    if (same) {
        motion->caption_total_lines = d->total_lines;
        return;
    }
    if (!reduced_motion && motion->caption_line_count == (uint32_t)max_lines &&
        d->line_count == (uint32_t)max_lines) {
        bool shifted_one = max_lines >= 2 && lines_match(next_lines[0], motion->caption_lines[1]) &&
                           (!lines_match(next_lines[0], motion->caption_lines[0]) ||
                            d->total_lines > motion->caption_total_lines);
        bool shifted_two = !shifted_one && max_lines == 3 &&
                           lines_match(next_lines[0], motion->caption_lines[2]) &&
                           !lines_match(next_lines[0], motion->caption_lines[0]);
        if (shifted_one || shifted_two) {
            const char *outgoing = shifted_one ? motion->caption_lines[0] : motion->caption_lines[1];
            memcpy(motion->caption_roll_line, outgoing, strlen(outgoing) + 1);
            motion->caption_roll_step = line_step;
            motion->caption_roll_offset = line_step;
        }
    }
    for (uint32_t i = 0; i < d->line_count; i++) {
        memcpy(motion->caption_lines[i], next_lines[i], strlen(next_lines[i]) + 1);
    }
    motion->caption_line_count = d->line_count;
    motion->caption_total_lines = d->total_lines;
}

static void emit_caption_text(struct paint *p, float x, float y, float w, float line_h,
                              const char *text, size_t length, float size, uint32_t rgb,
                              float alpha, bool clipped) {
    umber_command *c = box(p, UMBER_TEXT, x, y, w, line_h, 0, rgb, alpha);
    c->text = text;
    c->length = (uint32_t)length;
    c->p[0] = size;
    c->p[1] = 400;
    if (clipped) {
        c->clip = 1;
    }
}

static bool caption_single(struct paint p, umber *g, struct motion *motion, float appear,
                           const struct theme *theme) {
    struct drawing *d = p.drawing;
    const char *text = motion->caption;
    const float scale = p.scale, size = 13 * scale;
    if (d->caption_scale != scale || d->caption_multiline || strcmp(text, d->caption) != 0) {
        size_t length = strlen(text);
        memcpy(d->caption, text, length + 1);
        d->caption_scale = scale;
        d->caption_multiline = false;
        d->fitted[0] = '\0';
        d->extent = (umber_extent){0};
        if (!g || !umber_ellipsize(g, text, length, size, 400, 0, caption_text_max * scale,
                                   UMBER_ELLIPSIZE_START, d->fitted, sizeof(d->fitted), &d->extent)) {
            return false;
        }
    }
    if (!d->fitted[0]) {
        return false;
    }

    float text_width = d->extent.width / scale;
    float target = clamp(text_width + 22, 32, caption_max_width);
    motion->caption_target_width = target;
    motion->caption_target_height = caption_h;
    if (theme->reduced_motion || motion->caption_width <= 0) {
        motion->caption_width = target;
    }
    motion->caption_height = caption_h;

    float expand = theme->reduced_motion ? 1 : clamp((appear - .22f) / .78f, 0, 1);
    float pill_alpha = theme->reduced_motion ? 1 : clamp(appear / .30f, 0, 1);
    float text_alpha = theme->reduced_motion ? 1 : clamp((appear - .38f) / .62f, 0, 1);
    float width = caption_h + (motion->caption_width - caption_h) * expand;
    float y = caption_bottom - caption_h;
    float x = middle - width / 2;
    p.alpha *= pill_alpha;

    rounded_shadow(&p, x, y, width, caption_h, caption_h / 2, 3, theme->shadow_blur * (9.f / 14),
                   theme->shadow_opacity * .85f, theme->light);
    fill(&p, x, y, width, caption_h, caption_h / 2, theme->caption_surface, theme->caption_alpha);
    rounded_border(&p, x, y, width, caption_h, caption_h / 2, theme->rim_idle | (uint32_t)31 << 24);

    if (text_alpha <= 0 || width <= 18) {
        return false;
    }
    float line = d->extent.line / scale;
    float text_box = fmaxf(width - 16, text_width) + 2;
    bool clipped = width + caption_width_epsilon < target;
    emit_caption_text(&p, middle - text_width / 2, y + caption_h / 2 - line / 2, text_box, line,
                      d->fitted, strlen(d->fitted), size, theme->text, text_alpha, clipped);
    if (clipped) {
        float clip_x = (x + 8 - middle) * scale + p.x_offset;
        float clip_y = (y - center) * scale + p.y_offset;
        d->clip[0] = (int32_t)floorf(clip_x);
        d->clip[1] = (int32_t)floorf(clip_y);
        d->clip[2] = (int32_t)ceilf(fmaxf(0, width - 16) * scale);
        d->clip[3] = (int32_t)ceilf(caption_h * scale);
        return true;
    }
    return false;
}

static bool caption_live(struct paint p, umber *g, struct motion *motion, float appear,
                         const struct theme *theme) {
    struct drawing *d = p.drawing;
    const char *text = motion->caption;
    const float scale = p.scale, size = 13 * scale;
    const int max_lines = theme->live_transcript_lines == 3 ? 3 : 2;
    if (d->caption_scale != scale || !d->caption_multiline || d->caption_max_lines != max_lines ||
        strcmp(text, d->caption) != 0) {
        if (d->caption_scale != scale) {
            motion->caption_roll_offset = 0;
            motion->caption_roll_line[0] = '\0';
        }
        size_t length = strlen(text);
        memcpy(d->caption, text, length + 1);
        d->caption_scale = scale;
        d->caption_multiline = true;
        d->caption_max_lines = max_lines;
        wrap_live_caption(g, d->caption, length, size, scale, max_lines, d);
    }
    if (!d->line_count) {
        return false;
    }

    float line_h = d->line_height;
    float line_step = ceilf(fmaxf(line_h, 15.0f) + 2.0f);
    float target_w = d->line_count == 1 ? clamp(d->lines[0].width + 22.0f, 32.0f, caption_max_width)
                                        : caption_max_width;
    float target_h = d->line_count == 1
                         ? caption_h
                         : fminf(12.0f + line_h + (float)(d->line_count - 1) * line_step,
                                 caption_bottom - caption_top_margin);
    update_roll_state(motion, d, max_lines, line_step, theme->reduced_motion);

    motion->caption_target_width = target_w;
    motion->caption_target_height = target_h;
    if (theme->reduced_motion || motion->caption_width <= 0) {
        motion->caption_width = target_w;
    }
    if (theme->reduced_motion || motion->caption_height <= 0) {
        motion->caption_height = target_h;
    }

    float expand = theme->reduced_motion ? 1 : clamp((appear - .22f) / .78f, 0, 1);
    float pill_alpha = theme->reduced_motion ? 1 : clamp(appear / .30f, 0, 1);
    float text_alpha = theme->reduced_motion ? 1 : clamp((appear - .38f) / .62f, 0, 1);
    float height = caption_h + (motion->caption_height - caption_h) * expand;
    float width = fmaxf(caption_h, caption_h + (motion->caption_width - caption_h) * expand);
    float radius = fminf(fminf(width, height) * .5f, caption_max_radius);
    float y = caption_bottom - height;
    float x = middle - width / 2;
    p.alpha *= pill_alpha;

    rounded_shadow(&p, x, y, width, height, radius, 3, theme->shadow_blur * (9.f / 14),
                   theme->shadow_opacity * .85f, theme->light);
    fill(&p, x, y, width, height, radius, theme->caption_surface, theme->caption_alpha);
    rounded_border(&p, x, y, width, height, radius, theme->rim_idle | (uint32_t)31 << 24);

    if (text_alpha <= 0 || width <= 18) {
        return false;
    }
    float roll = theme->reduced_motion ? 0.0f : motion->caption_roll_offset;
    float roll_step = motion->caption_roll_step > 0.0f ? motion->caption_roll_step : line_step;
    float roll_frac = roll > 0.0f ? clamp(roll / roll_step, 0.0f, 1.0f) : 0.0f;
    bool clipped = width + caption_width_epsilon < target_w ||
                   height + caption_width_epsilon < target_h || roll > 0.0f;
    float text_x = (d->line_count == 1 && roll <= 0.0f) ? (middle - d->lines[0].width * .5f)
                                                        : (middle - target_w * .5f + 10.0f);
    float block_h = line_h + (float)(d->line_count - 1) * line_step;
    float base_top = (caption_bottom - target_h) + (target_h - block_h) * .5f;

    if (roll > 0.0f && motion->caption_roll_line[0]) {
        size_t rlen = strlen(motion->caption_roll_line);
        memcpy(d->roll_text, motion->caption_roll_line, rlen + 1);
        float roll_w = measure_span(g, d->roll_text, rlen, size).width / scale;
        float out_y = base_top - (roll_step - roll);
        emit_caption_text(&p, text_x, out_y, fmaxf(caption_text_max, roll_w) + 2.0f, line_h,
                          d->roll_text, rlen, size, theme->text, text_alpha * roll_frac, clipped);
    }
    for (uint32_t i = 0; i < d->line_count; i++) {
        float line_y = base_top + (float)i * line_step + roll;
        float line_alpha = text_alpha;
        if (roll > 0.0f && i + 1 == d->line_count) {
            line_alpha *= 1.0f - .55f * roll_frac;
        }
        float box_w = fmaxf(d->line_count == 1 ? width - 16.0f : caption_text_max, d->lines[i].width) + 2.0f;
        emit_caption_text(&p, text_x, line_y, box_w, line_h, d->caption + d->lines[i].start,
                          d->lines[i].length, size, theme->text, line_alpha, clipped);
    }
    if (clipped) {
        float pad_v = roll > 0.0f ? 4.0f : 1.0f;
        float clip_x = (x + 8.0f - middle) * scale + p.x_offset;
        float clip_y = (y + pad_v - center) * scale + p.y_offset;
        d->clip[0] = (int32_t)floorf(clip_x);
        d->clip[1] = (int32_t)floorf(clip_y);
        d->clip[2] = (int32_t)ceilf(fmaxf(0.0f, width - 16.0f) * scale);
        d->clip[3] = (int32_t)ceilf(fmaxf(0.0f, height - 2.0f * pad_v) * scale);
        return true;
    }
    return false;
}

static bool caption(struct paint p, umber *g, struct motion *motion, double now,
                    const struct theme *theme) {
    float appear = theme->reduced_motion ? motion->caption_visible : motion_caption_appear(motion, now);
    if (!motion->caption[0] || appear <= 0) {
        return false;
    }
    if (motion->caption_multiline) {
        return caption_live(p, g, motion, appear, theme);
    }
    return caption_single(p, g, motion, appear, theme);
}

umber_frame draw(struct drawing *drawing, umber *g, const struct status *status,
                 struct motion *motion, float scale, double now, const struct theme *theme) {
    const struct theme fallback = theme ? (struct theme){0} : theme_default_dark();
    if (!theme) {
        theme = &fallback;
    }
    (void)status;
    drawing->count = 0;
    float alpha = theme->reduced_motion ? motion->visible : motion_appear(motion, now);
    if (motion->phase == IDLE || alpha <= 0) {
        return (umber_frame){0};
    }

    struct paint p = {
        .drawing = drawing, .scale = scale * (.94f + .06f * alpha), .alpha = alpha,
        .x_offset = middle * scale, .y_offset = (center + 6 * (1 - alpha)) * scale,
    };
    float x = middle - pill_w / 2;
    rounded_shadow(&p, x, pill_y, pill_w, pill_h, pill_h / 2, 3,
                   theme->shadow_blur, theme->shadow_opacity, theme->light);
    fill(&p, x, pill_y, pill_w, pill_h, pill_h / 2, theme->surface, theme->surface_alpha);
    umber_command *sheen = box(&p, UMBER_GRADIENT, x, pill_y, pill_w, pill_h, pill_h / 2,
                               0xffffff, theme->sheen_alpha);
    sheen->colour2 = 0xffffff;
    sheen->p[0] = 90;
    rounded_border(&p, x, pill_y, pill_w, pill_h, pill_h / 2, rim(motion, now, theme));
    for (enum phase phase = STARTING; phase < PHASE_COUNT; phase++) {
        glyph(p, motion, phase, now, theme);
    }
    bool clipped = caption(p, g, motion, now, theme);

    return (umber_frame){
        .commands = drawing->commands, .count = drawing->count,
        .clips = clipped ? drawing->clip : NULL, .clip_count = clipped ? 1 : 0,
    };
}
