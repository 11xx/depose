#include "draw.h"

#include <math.h>
#include <string.h>

static const double show_time = .140, hide_time = .120, blend_time = .100;
static const float middle = WIDTH / 2.f, center = 70;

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

void motion_step(struct motion *motion, const struct status *status, double now) {
    float dt = clamp((float)(now - motion->last_frame), 0, .05f);
    motion->last_frame = now;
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

bool motion_animated(const struct motion *motion, const struct status *status, double now) {
    if (!motion->visible)
        return now < motion_hide_deadline(motion);
    if (now < motion->visibility_at + show_time)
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

static void shadow(struct paint *p, float x, float y, float w, float h, float blur, float alpha) {
    box(p, UMBER_SHADOW, x, y + 4, w, h, h / 2, 0, alpha)->p[0] = blur * p->scale;
}

static void border(struct paint *p, float x, float y, float w, float h, uint32_t rgba) {
    box(p, UMBER_BORDER, x, y, w, h, h / 2, rgba & 0xffffff, (rgba >> 24) / 255.f)->p[0] = p->scale;
}

static uint32_t rim(const struct motion *motion, double now) {
    static const float colours[PHASE_COUNT][4] = {
        [STARTING] = {255, 255, 255, .16f}, [RECORDING] = {255, 255, 255, .16f},
        [PROCESSING] = {202, 225, 255, .27f},
        [DELIVERED] = {92, 224, 160, .35f}, [FAILED] = {255, 107, 107, .38f},
    };
    float channels[4] = {0};
    for (enum phase phase = STARTING; phase < PHASE_COUNT; phase++) {
        float a = phase_alpha(motion, phase, now);
        for (int i = 0; i < 4; i++)
            channels[i] += a * colours[phase][i];
    }
    return rgba(lroundf(channels[0]), lroundf(channels[1]), lroundf(channels[2]), channels[3]);
}

static void stroke(struct paint *p, float x, float y, float length, float h, float angle) {
    umber_command *turn = box(p, UMBER_TURN, x - length / 2, y - h / 2, length, h, 0, 0, 0);
    turn->p[0] = angle;
    turn->ref = 1;
    fill(p, x - length / 2, y - h / 2, length, h, h / 2, 0xace86c, 1);
}

static void glyph(struct paint p, const struct motion *motion, enum phase phase, double now) {
    float alpha = phase_alpha(motion, phase, now);
    if (alpha <= 0)
        return;
    p.alpha *= alpha;
    double age = phase == motion->phase ? now - motion->phase_at : 1;
    const uint32_t light = 0xfaf7f5;
    switch (phase) {
    case STARTING: {
        umber_command *arc = box(&p, UMBER_ARC, middle - 7.5f, center - 7.5f, 15, 15, 0, light, .88f);
        arc->p[0] = 2 * p.scale;
        arc->p[1] = (float)fmod(now * 1.25, 1);
        arc->p[2] = .72f;
        break;
    }
    case RECORDING:
        for (int i = 0; i < LEVELS; i++) {
            float bar = motion->bars[i], half = 2 + 11.5f * bar;
            float x = middle + (i - LEVELS / 2) * 6.2f - 1.6f;
            fill(&p, x, center - half, 3.2f, 2 * half, 1.6f, light, .55f + .45f * bar);
        }
        break;
    case PROCESSING:
        for (int i = 0; i < 3; i++) {
            float wave = (float)sin(now * 5.5 - i * 1.1);
            float r = 2.6f + .6f * wave;
            fill(&p, middle + (i - 1) * 11 - r, center - 2 * wave - r, 2 * r, 2 * r, r,
                 light, .75f + .25f * wave);
        }
        break;
    case DELIVERED: {
        float pop = 1 - .18f * cube(1 - clamp((float)(age / .140), 0, 1));
        stroke(&p, middle - 4.4f * pop, center + 2.2f * pop, 8.5f * pop, 2.8f * pop, 45);
        stroke(&p, middle + 3.4f * pop, center - .8f * pop, 16 * pop, 2.8f * pop, -48);
        break;
    }
    case FAILED: {
        float damping = 1 - clamp((float)(age / .180), 0, 1);
        float x = middle + 3 * damping * damping * (float)sin(age * 96);
        fill(&p, x - 1.5f, center - 9, 3, 11, 1.5f, 0x7a7aff, 1);
        fill(&p, x - 1.6f, center + 5, 3.2f, 3.2f, 1.6f, 0x7a7aff, 1);
        break;
    }
    case IDLE:
    case PHASE_COUNT:
        break;
    }
}

static void caption(struct paint *p, umber *g, const char *text) {
    if (!text[0])
        return;
    struct drawing *d = p->drawing;
    const float scale = p->scale, size = 13 * scale;
    if (d->caption_scale != scale || strcmp(text, d->caption) != 0) {
        size_t length = strlen(text);
        memcpy(d->caption, text, length + 1);
        d->caption_scale = scale;
        d->fitted[0] = '\0';
        if (!umber_ellipsize(g, text, length, size, 400, 0, (WIDTH - 44) * scale,
                            UMBER_ELLIPSIZE_START, d->fitted, sizeof(d->fitted), NULL))
            return;
        d->extent = umber_measure(g, d->fitted, strlen(d->fitted), size, 400, 0, 0, NULL, 0);
    }
    if (!d->fitted[0])
        return;

    float text_width = d->extent.width / scale;
    float width = clamp(text_width + 22, 32, WIDTH - 24);
    float x = middle - width / 2;
    shadow(p, x, 8, width, 28, 10, .40f);
    fill(p, x, 8, width, 28, 14, 0x161211, .92f);
    border(p, x, 8, width, 28, rgba(255, 255, 255, .12f));
    float line = d->extent.line / scale;
    umber_command *c = box(p, UMBER_TEXT, middle - text_width / 2, 22 - line / 2,
                           width - 16, line, 0, 0xffffff, 1);
    c->text = d->fitted;
    c->length = strlen(d->fitted);
    c->p[0] = size;
    c->p[1] = 400;
}

umber_frame draw(struct drawing *drawing, umber *g, const struct status *status,
                 const struct motion *motion, float scale, double now) {
    drawing->count = 0;
    float alpha = motion_appear(motion, now);
    if (motion->phase == IDLE || alpha <= 0)
        return (umber_frame){0};

    struct paint p = {
        .drawing = drawing, .scale = scale * (.94f + .06f * alpha), .alpha = alpha,
        .x_offset = middle * scale, .y_offset = (center + 6 * (1 - alpha)) * scale,
    };
    float x = middle - 66;
    shadow(&p, x, 48, 132, 44, 18, .48f);
    fill(&p, x, 48, 132, 44, 22, 0x161211, .94f);
    umber_command *sheen = box(&p, UMBER_GRADIENT, x, 48, 132, 44, 22, 0xffffff, .07f);
    sheen->colour2 = 0xffffff;
    sheen->p[0] = 90;
    border(&p, x, 48, 132, 44, rim(motion, now));
    for (enum phase phase = STARTING; phase < PHASE_COUNT; phase++)
        glyph(p, motion, phase, now);
    caption(&p, g, status->caption);

    return (umber_frame){.commands = drawing->commands, .count = drawing->count};
}
