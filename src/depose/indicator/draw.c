#include "draw.h"

#include <math.h>
#include <string.h>

static const double show_time = .140, hide_time = .120, blend_time = .100;
static const double caption_show_time = .180, caption_hide_time = .180;
static const float middle = WIDTH / 2.f, center = 80;
static const float pill_y = 58, pill_w = 132, pill_h = 44;
static const float caption_y = 18, caption_h = 28;
static const float caption_max_width = WIDTH - 40, caption_text_max = WIDTH - 60;
static const float caption_width_tau = .055f, caption_width_epsilon = .25f;

static float clamp(float value, float min, float max) {
    return fminf(max, fmaxf(min, value));
}

static float progress(double now, double start, double duration) {
    return clamp((float)((now - start) / duration), 0, 1);
}

static float cube(float x) {
    return x * x * x;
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
    if (motion->phase == phase || phase == IDLE)
        return;
    for (enum phase p = STARTING; p < PHASE_COUNT; p++)
        motion->from[p] = phase_alpha(motion, p, now);
    motion->phase = phase;
    motion->phase_at = now;
}

static bool caption_width_animating(const struct motion *motion) {
    return motion->caption_width > 0 && motion->caption_target_width > 0 &&
           fabsf(motion->caption_target_width - motion->caption_width) >= caption_width_epsilon;
}

void motion_step(struct motion *motion, const struct status *status, double now,
                 const struct theme *theme) {
    if (theme && theme->reduced_motion) {
        motion->last_frame = now;
        motion->appear_from = motion->visible ? 1 : 0;
        memset(motion->from, 0, sizeof(motion->from));
        motion->from[motion->phase] = 1;
        memcpy(motion->caption, status->caption, strlen(status->caption) + 1);
        motion->caption_visible = status->caption[0] != '\0';
        motion->caption_appear_from = motion->caption_visible ? 1 : 0;
        for (int i = 0; i < LEVELS; i++)
            motion->bars[i] = sqrtf(status->levels[i]);
        return;
    }
    float dt = clamp((float)(now - motion->last_frame), 0, .05f);
    motion->last_frame = now;

    if (status->caption[0]) {
        if (strcmp(motion->caption, status->caption) != 0)
            memcpy(motion->caption, status->caption, strlen(status->caption) + 1);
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
        motion->caption_width = 0;
        motion->caption_target_width = 0;
    }

    if (caption_width_animating(motion)) {
        float delta = motion->caption_target_width - motion->caption_width;
        motion->caption_width += delta * -expm1f(-dt / caption_width_tau);
        if (fabsf(motion->caption_target_width - motion->caption_width) < caption_width_epsilon)
            motion->caption_width = motion->caption_target_width;
    }

    if (status->phase != RECORDING)
        return;
    for (int i = 0; i < LEVELS; i++) {
        float target = sqrtf(status->levels[i]);
        float delta = target - motion->bars[i];
        float tau = delta > 0 ? .045f : .14f;
        motion->bars[i] += delta * -expm1f(-dt / tau);
        if (fabsf(target - motion->bars[i]) < .001f)
            motion->bars[i] = target;
    }
}

bool motion_animated(const struct motion *motion, const struct status *status, double now,
                     const struct theme *theme) {
    if (theme && theme->reduced_motion)
        return false;
    if (!motion->visible)
        return now < motion_hide_deadline(motion);
    if (now < motion->visibility_at + show_time)
        return true;
    if (motion->caption_visible && motion->caption_appear_from < 1 &&
        now < motion->caption_at + caption_show_time)
        return true;
    if (!motion->caption_visible && motion->caption[0] &&
        now < motion->caption_at + caption_hide_time)
        return true;
    if (caption_width_animating(motion))
        return true;
    switch (motion->phase) {
    case STARTING:
    case PROCESSING:
        return true;
    case RECORDING:
        for (int i = 0; i < LEVELS; i++)
            if (motion->bars[i] != sqrtf(status->levels[i]))
                return true;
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

static void shadow(struct paint *p, float x, float y, float w, float h, float dy,
                   float blur, float alpha, bool light) {
    uint32_t color = light ? 0x74614e : 0;
    box(p, UMBER_SHADOW, x, y + dy, w, h, h / 2, color, alpha)->p[0] = blur * p->scale;
}

static void border(struct paint *p, float x, float y, float w, float h, uint32_t rgba) {
    box(p, UMBER_BORDER, x, y, w, h, h / 2, rgba & 0xffffff, (rgba >> 24) / 255.f)->p[0] = p->scale;
}

static float recording_energy(const struct motion *motion) {
    float sum = 0;
    for (int i = 0; i < LEVELS; i++)
        sum += motion->bars[i];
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
        for (int i = 0; i < 3; i++)
            channels[i] += a * ((colours[phase] >> (i * 8)) & 255);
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
    if (alpha <= 0)
        return;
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

static bool caption(struct paint p, umber *g, struct motion *motion, double now,
                    const struct theme *theme) {
    float appear = theme->reduced_motion ? motion->caption_visible : motion_caption_appear(motion, now);
    if (!motion->caption[0] || appear <= 0)
        return false;
    struct drawing *d = p.drawing;
    const char *text = motion->caption;
    const float scale = p.scale, size = 13 * scale;
    if (d->caption_scale != scale || strcmp(text, d->caption) != 0) {
        size_t length = strlen(text);
        memcpy(d->caption, text, length + 1);
        d->caption_scale = scale;
        d->fitted[0] = '\0';
        d->extent = (umber_extent){0};
        if (!umber_ellipsize(g, text, length, size, 400, 0, caption_text_max * scale,
                             UMBER_ELLIPSIZE_START, d->fitted, sizeof(d->fitted), &d->extent))
            return false;
    }
    if (!d->fitted[0])
        return false;

    float text_width = d->extent.width / scale;
    float target = clamp(text_width + 22, 32, caption_max_width);
    motion->caption_target_width = target;
    if (theme->reduced_motion || motion->caption_width <= 0)
        motion->caption_width = target;

    float expand = theme->reduced_motion ? 1 : clamp((appear - .22f) / .78f, 0, 1);
    float pill_alpha = theme->reduced_motion ? 1 : clamp(appear / .30f, 0, 1);
    float text_alpha = theme->reduced_motion ? 1 : clamp((appear - .38f) / .62f, 0, 1);
    float width = caption_h + (motion->caption_width - caption_h) * expand;
    float y = caption_y;
    float x = middle - width / 2;
    p.alpha *= pill_alpha;

    shadow(&p, x, y, width, caption_h, 3, theme->shadow_blur * (9.f / 14),
           theme->shadow_opacity * .85f, theme->light);
    fill(&p, x, y, width, caption_h, caption_h / 2, theme->caption_surface, theme->caption_alpha);
    border(&p, x, y, width, caption_h, theme->rim_idle | (uint32_t)31 << 24);

    if (text_alpha <= 0 || width <= 18)
        return false;

    float line = d->extent.line / scale;
    float text_box = fmaxf(width - 16, text_width) + 2;
    umber_command *c = box(&p, UMBER_TEXT, middle - text_width / 2, y + caption_h / 2 - line / 2,
                           text_box, line, 0, theme->text, text_alpha);
    c->text = d->fitted;
    c->length = strlen(d->fitted);
    c->p[0] = size;
    c->p[1] = 400;

    if (width + caption_width_epsilon < target) {
        float clip_x = (x + 8 - middle) * scale + p.x_offset;
        float clip_y = (y - center) * scale + p.y_offset;
        d->clip[0] = (int32_t)floorf(clip_x);
        d->clip[1] = (int32_t)floorf(clip_y);
        d->clip[2] = (int32_t)ceilf(fmaxf(0, width - 16) * scale);
        d->clip[3] = (int32_t)ceilf(caption_h * scale);
        c->clip = 1;
        return true;
    }
    return false;
}

umber_frame draw(struct drawing *drawing, umber *g, const struct status *status,
                 struct motion *motion, float scale, double now, const struct theme *theme) {
    const struct theme fallback = theme ? (struct theme){0} : theme_default_dark();
    if (!theme)
        theme = &fallback;
    (void)status;
    drawing->count = 0;
    float alpha = theme->reduced_motion ? motion->visible : motion_appear(motion, now);
    if (motion->phase == IDLE || alpha <= 0)
        return (umber_frame){0};

    struct paint p = {
        .drawing = drawing, .scale = scale * (.94f + .06f * alpha), .alpha = alpha,
        .x_offset = middle * scale, .y_offset = (center + 6 * (1 - alpha)) * scale,
    };
    float x = middle - pill_w / 2;
    shadow(&p, x, pill_y, pill_w, pill_h, 3, theme->shadow_blur, theme->shadow_opacity, theme->light);
    fill(&p, x, pill_y, pill_w, pill_h, pill_h / 2, theme->surface, theme->surface_alpha);
    umber_command *sheen = box(&p, UMBER_GRADIENT, x, pill_y, pill_w, pill_h, pill_h / 2,
                               0xffffff, theme->sheen_alpha);
    sheen->colour2 = 0xffffff;
    sheen->p[0] = 90;
    border(&p, x, pill_y, pill_w, pill_h, rim(motion, now, theme));
    for (enum phase phase = STARTING; phase < PHASE_COUNT; phase++)
        glyph(p, motion, phase, now, theme);
    bool clipped = caption(p, g, motion, now, theme);

    return (umber_frame){
        .commands = drawing->commands, .count = drawing->count,
        .clips = clipped ? drawing->clip : NULL, .clip_count = clipped ? 1 : 0,
    };
}
