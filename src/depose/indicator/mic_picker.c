#ifdef __clang__
#pragma STDC FP_CONTRACT OFF
#endif
#define _POSIX_C_SOURCE 200809L
#include "customize.h"

#include <math.h>
#include <stdalign.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <gishur.h>
#include <json-c/json.h>
#include <linux/input-event-codes.h>
#include <umber_vulkan.h>

enum {
    PICKER_WIDTH = 540,
    PICKER_HEIGHT = 374,
    PICKER_MIN_WIDTH = 460,
    PICKER_MIN_HEIGHT = 330,
    MAX_ITEMS = 64,
    MAX_VISIBLE = 4,
    MAX_TEXT = 256,
    DRAW_TEXT_CAP = MAX_TEXT + 8,
    LAYOUT_MAX_NODES = 256,
    LAYOUT_MAX_ATTACH = 8,
    LAYOUT_MAX_DEPTH = 16,
    LAYOUT_MAX_EVALS = 2048,
    LAYOUT_MAX_TEXT_CALLS = 128,
    LAYOUT_MAX_CACHE = 64,
    LAYOUT_MEM_BYTES = 196608,
};

enum control {
    NO_CONTROL,
    DROPDOWN,
    USE_DEFAULT,
    CANCEL,
    SAVE,
    ITEM_FIRST,
    ITEM_LAST = ITEM_FIRST + MAX_VISIBLE - 1,
    CONTROL_COUNT
};

enum layout_id {
    LY_BTN_TEXT_BASE = 32,
    LY_TITLE = 64,
    LY_SUBTITLE,
    LY_SECTION,
    LY_TRIGGER_TEXT,
    LY_CHEVRON,
    LY_CARD,
    LY_STATUS_DOT,
    LY_STATUS_TEXT,
    LY_DEVICE_TEXT,
    LY_HINT,
    LY_DIVIDER,
    LY_MENU_BOX,
    LY_MENU_VIEWPORT,
    LY_SCROLL_TRACK,
    LY_MENU_ROW_BASE = 256,
    LY_MENU_TITLE_BASE = 384,
    LY_MENU_SUB_BASE = 512,
    LY_ANON_BASE = 1000,
};

enum text_style {
    STYLE_125 = 0,
    STYLE_13,
    STYLE_135,
    STYLE_21,
};

static const float style_sizes[] = {
    [STYLE_125] = 12.5f,
    [STYLE_13] = 13.0f,
    [STYLE_135] = 13.5f,
    [STYLE_21] = 21.0f,
};

struct control_box {
    float x, y, w, h;
};

struct depose_text_host {
    umber *graphics;
    float scale;
};

struct layout_builder {
    gishur_ctx *ctx;
    uint64_t anon_id;
    gishur_status status;
};

struct depose_snap_ctx {
    float origin_x;
    float origin_y;
};

struct item {
    bool is_default;
    bool available;
    char name[MAX_TEXT];
    char title[MAX_TEXT];
    char subtitle[MAX_TEXT];
};

struct studio {
    struct item items[MAX_ITEMS];
    int item_count;
    int selected;
    int scroll;
    bool open;
    bool light;
    bool running;
    char config_hint[MAX_TEXT];
    enum control focus;
    enum control hover;
    enum control pressed;
    float scale_x, scale_y, origin_x, origin_y;
    struct control_box controls[CONTROL_COUNT];
    struct control_box menu_box;
    umber_command commands[192];
    int32_t clips[4];
    uint32_t clip_count;
    uint32_t count;
    char draw_text[24][DRAW_TEXT_CAP];
    int text_used;
    _Alignas(max_align_t) unsigned char layout_mem[LAYOUT_MEM_BYTES];
    gishur_ctx *layout;
};

struct chrome {
    uint32_t background, ink, quiet, border, button, hover, hover_border, selected, focus, tint, tint_hover;
    uint32_t menu_bg, ok, warn;
};

#define RGB(hex) (((hex) & 255U) << 16 | ((hex) & 0xff00U) | ((hex) >> 16))
#define OPAQUE(hex) (0xff000000U | RGB(hex))

static struct chrome chrome(bool light) {
    return light ? (struct chrome){OPAQUE(0xf4f5f8U), OPAQUE(0x172032U), OPAQUE(0x4c5970U), OPAQUE(0xc8d0deU),
                                   OPAQUE(0xe9edf4U), OPAQUE(0xdfe6f2U), OPAQUE(0x98a8c2U), OPAQUE(0xd5e3f6U),
                                   OPAQUE(0x285793U), OPAQUE(0x244e88U), OPAQUE(0x1d4072U),
                                   OPAQUE(0xffffffU), OPAQUE(0x18724aU), OPAQUE(0xaa2942U)} :
                   (struct chrome){OPAQUE(0x151a24U), OPAQUE(0xebf0fbU), OPAQUE(0xb0bdd3U), OPAQUE(0x414b61U),
                                   OPAQUE(0x222a3aU), OPAQUE(0x2a3448U), OPAQUE(0x5c6a86U), OPAQUE(0x303f57U),
                                   OPAQUE(0x9bbff6U), OPAQUE(0xa2c9ffU), OPAQUE(0xb8d6ffU),
                                   OPAQUE(0x1c2331U), OPAQUE(0x5ce0a0U), OPAQUE(0xff6b6bU)};
}

struct studio_window_spec studio_spec(const struct studio *studio) {
    (void)studio;
    return (struct studio_window_spec){
        .app_id = "depose-mic-picker",
        .title = "Dictation microphone",
        .label = "Microphone picker",
        .width = PICKER_WIDTH,
        .height = PICKER_HEIGHT,
        .min_width = PICKER_MIN_WIDTH,
        .min_height = PICKER_MIN_HEIGHT,
    };
}

double studio_now(void) {
    struct timespec time;
    clock_gettime(CLOCK_MONOTONIC, &time);
    return (double)time.tv_sec + (double)time.tv_nsec / 1e9;
}

bool studio_running(const struct studio *s) {
    return s->running;
}

bool studio_animate(const struct studio *s, double now) {
    (void)s;
    (void)now;
    return false;
}

static void clamp_scroll(struct studio *s) {
    int max_scroll = s->item_count > MAX_VISIBLE ? s->item_count - MAX_VISIBLE : 0;
    if (s->scroll < 0) {
        s->scroll = 0;
    }
    if (s->scroll > max_scroll) {
        s->scroll = max_scroll;
    }
}

static void reveal_selected(struct studio *s) {
    if (s->selected < s->scroll) {
        s->scroll = s->selected;
    } else if (s->selected >= s->scroll + MAX_VISIBLE) {
        s->scroll = s->selected - MAX_VISIBLE + 1;
    }
    clamp_scroll(s);
}

static void emit_save(const struct studio *s) {
    struct json_object *message = json_object_new_object();
    json_object_object_add(message, "action", json_object_new_string("save"));
    const struct item *chosen = &s->items[s->selected];
    if (chosen->is_default) {
        json_object_object_add(message, "source", NULL);
    } else {
        json_object_object_add(message, "source", json_object_new_string(chosen->name));
    }
    puts(json_object_to_json_string_ext(message, JSON_C_TO_STRING_PLAIN));
    fflush(stdout);
    json_object_put(message);
}

static void select_item(struct studio *s, int index) {
    if (index >= 0 && index < s->item_count) {
        s->selected = index;
        reveal_selected(s);
    }
    s->open = false;
    s->focus = DROPDOWN;
}

static void activate(struct studio *s, enum control id) {
    if (id == DROPDOWN) {
        s->open = !s->open;
        if (s->open) {
            reveal_selected(s);
        }
    } else if (id >= ITEM_FIRST && id <= ITEM_LAST) {
        select_item(s, s->scroll + (int)(id - ITEM_FIRST));
    } else if (id == USE_DEFAULT) {
        s->selected = 0;
        s->open = false;
        reveal_selected(s);
    } else if (id == SAVE) {
        emit_save(s);
        s->running = false;
    } else if (id == CANCEL) {
        s->running = false;
    }
}

static float positive_scale(float value) {
    return isfinite(value) && value > 0.0f ? value : 1.0f;
}

static umber_rect snap_ui_rect(const struct studio *s, float x, float y, float w, float h) {
    float sx = positive_scale(s->scale_x);
    float sy = positive_scale(s->scale_y);
    umber_rect r = umber_snap_rect(x, y, w, h, sx, sy);
    if (r.w > 0.0f && r.h > 0.0f) {
        r.x += s->origin_x;
        r.y += s->origin_y;
    }
    return r;
}

static gishur_rect depose_snap_gishur_rect(void *user_data, gishur_rect logical_rect,
                                           float scale_x, float scale_y) {
    const struct depose_snap_ctx *ctx = user_data;
    umber_rect snapped = umber_snap_rect(logical_rect.x, logical_rect.y,
                                         logical_rect.width, logical_rect.height,
                                         scale_x, scale_y);
    if (snapped.w <= 0.0f || snapped.h <= 0.0f) {
        return (gishur_rect){0.0f, 0.0f, 0.0f, 0.0f};
    }
    float ox = ctx ? ctx->origin_x : 0.0f;
    float oy = ctx ? ctx->origin_y : 0.0f;
    return (gishur_rect){snapped.x + ox, snapped.y + oy, snapped.w, snapped.h};
}

static gishur_hit_config make_hit_config(const struct studio *s, struct depose_snap_ctx *snap_ctx) {
    snap_ctx->origin_x = s->origin_x;
    snap_ctx->origin_y = s->origin_y;
    gishur_hit_config cfg = gishur_hit_config_default();
    cfg.scale_x = positive_scale(s->scale_x);
    cfg.scale_y = positive_scale(s->scale_y);
    cfg.snap = depose_snap_gishur_rect;
    cfg.snap_user_data = snap_ctx;
    return cfg;
}

static void publish_controls(struct studio *s, const gishur_frame *layout);

static void sync_menu_scroll(struct studio *s) {
    if (!s->open || !s->layout) {
        return;
    }
    gishur_scroll_update upd = {
        .id = gishur_id_make(LY_MENU_VIEWPORT),
        .offset_x = 0.0f,
        .offset_y = (float)s->scroll * 38.0f,
    };
    gishur_frame updated = {0};
    if (gishur_reposition_scrolls(s->layout, &upd, 1U, &updated) == GISHUR_OK) {
        publish_controls(s, &updated);
    }
}

static bool hit_query(const struct studio *s, float px, float py,
                      enum control *out_control, bool *out_in_menu) {
    *out_control = NO_CONTROL;
    *out_in_menu = false;
    if (!s->layout) {
        return false;
    }
    struct depose_snap_ctx snap_ctx = {0};
    gishur_hit_config cfg = make_hit_config(s, &snap_ctx);
    gishur_hit_result hits[32];
    uint32_t total = gishur_ctx_hit_test_all(s->layout, px, py, &cfg, hits,
                                             (uint32_t)(sizeof(hits) / sizeof(hits[0])));
    uint32_t count = total < (uint32_t)(sizeof(hits) / sizeof(hits[0]))
                         ? total
                         : (uint32_t)(sizeof(hits) / sizeof(hits[0]));
    if (s->open) {
        for (uint32_t i = 0; i < count; i++) {
            uint64_t val = hits[i].id.value;
            if (val >= (uint64_t)LY_MENU_ROW_BASE &&
                val < (uint64_t)(LY_MENU_ROW_BASE + s->item_count)) {
                int idx = (int)(val - (uint64_t)LY_MENU_ROW_BASE);
                int slot = idx - s->scroll;
                *out_in_menu = true;
                if (slot >= 0 && slot < MAX_VISIBLE) {
                    *out_control = (enum control)(ITEM_FIRST + slot);
                }
                return true;
            }
            if (val == LY_MENU_BOX || val == LY_MENU_VIEWPORT || val == LY_SCROLL_TRACK) {
                *out_in_menu = true;
                return true;
            }
            if (val == (uint64_t)DROPDOWN) {
                *out_control = DROPDOWN;
                return true;
            }
        }
        return false;
    }
    for (uint32_t i = 0; i < count; i++) {
        uint64_t val = hits[i].id.value;
        if (val >= (uint64_t)DROPDOWN && val <= (uint64_t)SAVE) {
            *out_control = (enum control)val;
            return true;
        }
    }
    return false;
}

static enum control hit(const struct studio *s, float px, float py) {
    enum control id = NO_CONTROL;
    bool in_menu = false;
    (void)hit_query(s, px, py, &id, &in_menu);
    return id;
}

bool studio_pointer(struct studio *s, float px, float py, int button) {
    if (button < 0) {
        enum control prev = s->hover;
        s->hover = hit(s, px, py);
        return s->hover != prev;
    }
    if (button == 0) {
        enum control id = hit(s, px, py);
        s->hover = id;
        if (s->pressed && s->pressed == id) {
            activate(s, id);
        }
        s->pressed = NO_CONTROL;
        return true;
    }
    enum control id = NO_CONTROL;
    bool in_menu = false;
    (void)hit_query(s, px, py, &id, &in_menu);
    s->hover = id;
    if (s->open && id == NO_CONTROL && !in_menu) {
        s->open = false;
        s->pressed = NO_CONTROL;
        s->focus = DROPDOWN;
        return true;
    }
    if (id != NO_CONTROL) {
        s->focus = id >= ITEM_FIRST ? DROPDOWN : id;
        s->pressed = id;
    }
    return true;
}

bool studio_pointer_leave(struct studio *s) {
    bool changed = s->hover != NO_CONTROL || s->pressed != NO_CONTROL;
    s->hover = NO_CONTROL;
    s->pressed = NO_CONTROL;
    return changed;
}

bool studio_scroll(struct studio *s, float delta) {
    if (delta == 0.0f || !s->open || s->item_count <= MAX_VISIBLE) {
        return false;
    }
    int prev = s->scroll;
    s->scroll += delta > 0.0f ? 1 : -1;
    clamp_scroll(s);
    if (s->scroll != prev) {
        sync_menu_scroll(s);
        return true;
    }
    return false;
}

enum studio_cursor studio_cursor(const struct studio *s) {
    if (s->pressed || s->hover != NO_CONTROL) {
        return STUDIO_CURSOR_POINTER;
    }
    return STUDIO_CURSOR_DEFAULT;
}

void studio_key(struct studio *s, uint32_t key, bool shift) {
    if (key == KEY_ESC) {
        if (s->open) {
            s->open = false;
            s->focus = DROPDOWN;
        } else {
            s->running = false;
        }
        return;
    }
    if (key == KEY_TAB) {
        if (s->open) {
            s->open = false;
            s->focus = DROPDOWN;
            return;
        }
        static const enum control order[] = {DROPDOWN, USE_DEFAULT, CANCEL, SAVE};
        int pos = 0;
        for (int i = 0; i < 4; i++) {
            if (order[i] == s->focus) {
                pos = i;
            }
        }
        s->focus = order[(pos + (shift ? 3 : 1)) % 4];
        return;
    }
    if (key == KEY_UP || key == KEY_DOWN) {
        if (s->open || s->focus == DROPDOWN || s->focus == NO_CONTROL) {
            int next = s->selected + (key == KEY_DOWN ? 1 : -1);
            if (next < 0) {
                next = 0;
            }
            if (next >= s->item_count) {
                next = s->item_count - 1;
            }
            s->selected = next;
            reveal_selected(s);
            s->focus = DROPDOWN;
        }
        return;
    }
    if (key == KEY_ENTER || key == KEY_SPACE) {
        if (s->open) {
            s->open = false;
            s->focus = DROPDOWN;
        } else if (s->focus != NO_CONTROL) {
            activate(s, s->focus);
        } else {
            activate(s, DROPDOWN);
        }
    }
}

static uint64_t text_rev(const char *text, uint32_t len) {
    uint64_t hash = UINT64_C(14695981039346656037);
    for (uint32_t i = 0; i < len; i++) {
        hash ^= (unsigned char)text[i];
        hash *= UINT64_C(1099511628211);
    }
    return hash ? hash : 1U;
}

static gishur_rev scale_env_rev(const umber *graphics, float scale) {
    uint32_t bits = 0U;
    memcpy(&bits, &scale, sizeof(bits));
    return gishur_rev_make(((uint64_t)(graphics != NULL) << 32) | (uint64_t)bits | (UINT64_C(1) << 40));
}

static gishur_status depose_measure_text(void *user_data, gishur_id node_id, const gishur_text_spec *text,
                                         const gishur_text_constraint *constraint,
                                         gishur_paragraph_result *out_result) {
    (void)node_id;
    (void)constraint;
    const struct depose_text_host *host = user_data;
    if (!text || !out_result) {
        return GISHUR_ERR_TEXT_MEASURE;
    }
    float size = text->style_id < (sizeof(style_sizes) / sizeof(style_sizes[0])) ? style_sizes[text->style_id] : 13.0f;
    *out_result = (gishur_paragraph_result){0};
    out_result->line_count = 1U;
    if (!host || !host->graphics || host->scale <= 0.0f) {
        out_result->width = (float)text->len * size * 0.55f;
        out_result->height = size * 1.45f;
        out_result->first_baseline = size * 1.10f;
        out_result->last_baseline = out_result->first_baseline;
        out_result->min_content_width = out_result->width;
        out_result->max_content_width = out_result->width;
        return GISHUR_OK;
    }
    umber_extent ext = umber_measure(host->graphics, text->utf8, text->len, size * host->scale, 400, 0, 0.0f, NULL, 0);
    float measured_h = ext.line > 0.0f ? ext.line / host->scale : size * 1.45f;
    out_result->width = ext.width / host->scale;
    out_result->height = fmaxf(measured_h, size * 1.45f);
    out_result->first_baseline = measured_h * 0.78f;
    out_result->last_baseline = out_result->first_baseline;
    out_result->min_content_width = out_result->width;
    out_result->max_content_width = out_result->width;
    return GISHUR_OK;
}

static bool ensure_layout(struct studio *s) {
    if (s->layout) {
        return true;
    }
    gishur_limits limits = {
        .max_nodes = LAYOUT_MAX_NODES,
        .max_attachments = LAYOUT_MAX_ATTACH,
        .max_depth = LAYOUT_MAX_DEPTH,
        .max_evals = LAYOUT_MAX_EVALS,
        .max_text_calls = LAYOUT_MAX_TEXT_CALLS,
        .max_cache_entries = LAYOUT_MAX_CACHE,
    };
    gishur_mem_desc mem = {
        .data = s->layout_mem,
        .size = sizeof(s->layout_mem),
        .alignment = _Alignof(max_align_t),
        .kind = GISHUR_STORAGE_RAW_BYTES,
    };
    return gishur_init(mem, &limits, &s->layout) == GISHUR_OK;
}

static gishur_node_idx push_node(struct layout_builder *b, const gishur_decl *decl) {
    if (b->status != GISHUR_OK) {
        return gishur_node_idx_invalid();
    }
    gishur_node_idx idx = gishur_node_idx_invalid();
    b->status = gishur_node_push(b->ctx, decl, &idx);
    return idx;
}

static gishur_id next_anon_id(struct layout_builder *b) {
    return gishur_id_make(LY_ANON_BASE + b->anon_id++);
}

static gishur_node_idx push_box(struct layout_builder *b, gishur_id id, gishur_node_idx parent,
                                gishur_axis axis, gishur_axis_sizing w, gishur_axis_sizing h,
                                gishur_edges pad, float gap) {
    gishur_decl d = gishur_decl_default(id, parent);
    d.axis = axis;
    d.width = w;
    d.height = h;
    d.padding = pad;
    d.gap = gap;
    return push_node(b, &d);
}

static gishur_node_idx push_spacer(struct layout_builder *b, gishur_node_idx parent,
                                   gishur_axis_sizing w, gishur_axis_sizing h) {
    return push_box(b, next_anon_id(b), parent, GISHUR_AXIS_HORIZONTAL, w, h, gishur_edges_all(0.0f), 0.0f);
}

static void push_text(struct layout_builder *b, gishur_id id, gishur_node_idx parent,
                      const char *text, enum text_style style, gishur_axis_sizing w, gishur_axis_sizing h) {
    uint32_t len = (uint32_t)strlen(text);
    gishur_decl d = gishur_decl_default(id, parent);
    d.rev = gishur_rev_make(text_rev(text, len));
    d.width = w;
    d.height = h;
    d.flags = GISHUR_DECL_HAS_TEXT;
    d.text.utf8 = text;
    d.text.len = len;
    d.text.style_id = (uint32_t)style;
    (void)push_node(b, &d);
}

static void push_button_node(struct layout_builder *b, gishur_node_idx parent, enum control id,
                             const char *text, float w, float h) {
    gishur_decl btn = gishur_decl_default(gishur_id_make((uint64_t)id), parent);
    btn.axis = GISHUR_AXIS_HORIZONTAL;
    btn.width = gishur_size_fixed(w);
    btn.height = gishur_size_fixed(h);
    btn.main_align = GISHUR_ALIGN_CENTER;
    btn.cross_align = GISHUR_ALIGN_CENTER;
    btn.padding = gishur_edges_xy(4.0f, 0.0f);
    gishur_node_idx bi = push_node(b, &btn);
    push_text(b, gishur_id_make((uint64_t)(LY_BTN_TEXT_BASE + (int)id)), bi, text, STYLE_13,
              gishur_size_fit(0.0f, 0.0f), gishur_size_fit(0.0f, 0.0f));
}

static void build_popover_layout(struct layout_builder *b, gishur_node_idx root, gishur_node_idx trigger,
                                 const struct studio *s) {
    int visible = s->item_count < MAX_VISIBLE ? s->item_count : MAX_VISIBLE;
    bool scrollable = s->item_count > MAX_VISIBLE;
    float viewport_h = (float)visible * 38.0f;

    gishur_attach pop = {
        .kind = GISHUR_ATTACH_POPOVER,
        .flags = 0U,
        .topology = gishur_topology_empty(),
        .data.popover = {
            .offset_x = 0.0f,
            .offset_y = 4.0f,
            .element_point = GISHUR_ANCHOR_LEFT_TOP,
            .target_point = GISHUR_ANCHOR_LEFT_BOTTOM,
        },
    };
    pop.topology.anchor_target = trigger;
    gishur_attach_idx ai = gishur_attach_idx_invalid();
    if (b->status == GISHUR_OK) {
        b->status = gishur_attach_push(b->ctx, &pop, &ai);
    }

    gishur_decl menu = gishur_decl_default(gishur_id_make(LY_MENU_BOX), root);
    menu.algo = GISHUR_ALGO_POPOVER;
    menu.axis = GISHUR_AXIS_HORIZONTAL;
    menu.width = gishur_size_fixed(492.0f);
    menu.height = gishur_size_fixed(viewport_h + 8.0f);
    menu.padding = gishur_edges_all(4.0f);
    menu.attach = ai;
    gishur_node_idx mi = push_node(b, &menu);

    gishur_attach sc = {
        .kind = GISHUR_ATTACH_CLIP_SCROLL,
        .flags = GISHUR_SCROLL_CLIP_X | GISHUR_SCROLL_CLIP_Y,
        .topology = gishur_topology_empty(),
        .data.scroll = {
            .scroll_x = 0.0f,
            .scroll_y = (float)s->scroll * 38.0f,
            .content_width = 0.0f,
            .content_height = (float)s->item_count * 38.0f,
        },
    };
    gishur_attach_idx sai = gishur_attach_idx_invalid();
    if (b->status == GISHUR_OK) {
        b->status = gishur_attach_push(b->ctx, &sc, &sai);
    }

    gishur_decl col = gishur_decl_default(gishur_id_make(LY_MENU_VIEWPORT), mi);
    col.axis = GISHUR_AXIS_VERTICAL;
    col.width = gishur_size_grow(0.0f, 0.0f);
    col.height = gishur_size_fixed(viewport_h);
    col.flags = GISHUR_DECL_CLIP;
    col.attach = sai;
    gishur_node_idx ci = push_node(b, &col);

    for (int idx = 0; idx < s->item_count; idx++) {
        gishur_node_idx row = push_box(b, gishur_id_make((uint64_t)(LY_MENU_ROW_BASE + idx)), ci,
                                       GISHUR_AXIS_VERTICAL, gishur_size_grow(0.0f, 0.0f),
                                       gishur_size_fixed(38.0f),
                                       gishur_edges_make(14.0f, 4.0f, 3.0f, 0.0f), 0.0f);
        (void)push_box(b, gishur_id_make((uint64_t)(LY_MENU_TITLE_BASE + idx)), row, GISHUR_AXIS_HORIZONTAL,
                       gishur_size_grow(0.0f, 0.0f), gishur_size_fixed(17.0f), gishur_edges_all(0.0f), 0.0f);
        (void)push_box(b, gishur_id_make((uint64_t)(LY_MENU_SUB_BASE + idx)), row, GISHUR_AXIS_HORIZONTAL,
                       gishur_size_grow(0.0f, 0.0f), gishur_size_fixed(10.5f * 1.45f), gishur_edges_all(0.0f), 0.0f);
    }

    if (scrollable) {
        gishur_node_idx slot = push_box(b, next_anon_id(b), mi, GISHUR_AXIS_VERTICAL,
                                        gishur_size_fixed(10.0f), gishur_size_grow(0.0f, 0.0f),
                                        gishur_edges_make(5.0f, 1.0f, 2.0f, 2.0f), 0.0f);
        (void)push_box(b, gishur_id_make(LY_SCROLL_TRACK), slot, GISHUR_AXIS_VERTICAL,
                       gishur_size_grow(0.0f, 0.0f), gishur_size_grow(0.0f, 0.0f),
                       gishur_edges_all(0.0f), 0.0f);
    }
}

static gishur_status solve_picker_layout(struct studio *s, umber *graphics, float scale, gishur_frame *out_frame) {
    if (!ensure_layout(s)) {
        return GISHUR_ERR_NO_CAPACITY;
    }
    struct depose_text_host host = {.graphics = graphics, .scale = scale};
    gishur_solve_config cfg = {
        .viewport_width = (float)PICKER_WIDTH,
        .viewport_height = (float)PICKER_HEIGHT,
        .env_rev = scale_env_rev(graphics, scale),
        .mode_flags = GISHUR_MODE_CORE | GISHUR_MODE_POPOVER,
        .text_host = {.measure = depose_measure_text, .user_data = &host},
    };
    gishur_status st = gishur_frame_begin(s->layout, &cfg);
    if (st != GISHUR_OK) {
        return st;
    }

    struct layout_builder b = {.ctx = s->layout, .anon_id = 0U, .status = GISHUR_OK};
    gishur_node_idx root = push_box(&b, next_anon_id(&b), gishur_node_idx_invalid(), GISHUR_AXIS_VERTICAL,
                                    gishur_size_fixed((float)PICKER_WIDTH), gishur_size_fixed((float)PICKER_HEIGHT),
                                    gishur_edges_make(24.0f, 24.0f, 20.0f, 18.0f), 0.0f);

    push_text(&b, gishur_id_make(LY_TITLE), root, "Dictation microphone", STYLE_21,
              gishur_size_fit(0.0f, 0.0f), gishur_size_fixed(32.0f));
    push_text(&b, gishur_id_make(LY_SUBTITLE), root, "Applies to the next recording", STYLE_125,
              gishur_size_fit(0.0f, 0.0f), gishur_size_fixed(32.0f));
    push_text(&b, gishur_id_make(LY_SECTION), root, "Input source", STYLE_13,
              gishur_size_fit(0.0f, 0.0f), gishur_size_fixed(24.0f));

    gishur_decl trig = gishur_decl_default(gishur_id_make(DROPDOWN), root);
    trig.axis = GISHUR_AXIS_HORIZONTAL;
    trig.width = gishur_size_grow(0.0f, 0.0f);
    trig.height = gishur_size_fixed(38.0f);
    trig.cross_align = GISHUR_ALIGN_CENTER;
    trig.padding = gishur_edges_make(12.0f, 6.0f, 0.0f, 0.0f);
    trig.gap = 6.0f;
    gishur_node_idx trigger = push_node(&b, &trig);
    (void)push_box(&b, gishur_id_make(LY_TRIGGER_TEXT), trigger, GISHUR_AXIS_HORIZONTAL,
                   gishur_size_grow(0.0f, 0.0f), gishur_size_fixed(13.5f * 1.45f), gishur_edges_all(0.0f), 0.0f);
    push_text(&b, gishur_id_make(LY_CHEVRON), trigger, s->open ? "^" : "v", STYLE_135,
              gishur_size_fixed(18.0f), gishur_size_fixed(13.5f * 1.45f));

    (void)push_spacer(&b, root, gishur_size_fixed(1.0f), gishur_size_fixed(12.0f));
    gishur_node_idx card = push_box(&b, gishur_id_make(LY_CARD), root, GISHUR_AXIS_VERTICAL,
                                    gishur_size_grow(0.0f, 0.0f), gishur_size_fixed(60.0f),
                                    gishur_edges_make(14.0f, 10.0f, 10.0f, 10.0f), 6.0f);
    gishur_node_idx srow = push_box(&b, next_anon_id(&b), card, GISHUR_AXIS_HORIZONTAL,
                                    gishur_size_grow(0.0f, 0.0f), gishur_size_fixed(18.0f),
                                    gishur_edges_all(0.0f), 8.0f);
    gishur_node_idx dslot = push_box(&b, next_anon_id(&b), srow, GISHUR_AXIS_VERTICAL,
                                     gishur_size_fixed(8.0f), gishur_size_fixed(14.0f),
                                     gishur_edges_make(0.0f, 0.0f, 6.0f, 0.0f), 0.0f);
    (void)push_box(&b, gishur_id_make(LY_STATUS_DOT), dslot, GISHUR_AXIS_HORIZONTAL,
                   gishur_size_fixed(8.0f), gishur_size_fixed(8.0f), gishur_edges_all(0.0f), 0.0f);
    (void)push_box(&b, gishur_id_make(LY_STATUS_TEXT), srow, GISHUR_AXIS_HORIZONTAL,
                   gishur_size_grow(0.0f, 0.0f), gishur_size_fixed(12.5f * 1.45f), gishur_edges_all(0.0f), 0.0f);
    (void)push_box(&b, gishur_id_make(LY_DEVICE_TEXT), card, GISHUR_AXIS_HORIZONTAL,
                   gishur_size_grow(0.0f, 0.0f), gishur_size_fixed(11.5f * 1.45f), gishur_edges_all(0.0f), 0.0f);

    (void)push_spacer(&b, root, gishur_size_fixed(1.0f), gishur_size_fixed(14.0f));
    (void)push_box(&b, gishur_id_make(LY_HINT), root, GISHUR_AXIS_HORIZONTAL,
                   gishur_size_grow(0.0f, 0.0f), gishur_size_fixed(11.5f * 1.45f), gishur_edges_all(0.0f), 0.0f);
    (void)push_spacer(&b, root, gishur_size_fixed(1.0f), gishur_size_grow(0.0f, 0.0f));
    (void)push_box(&b, gishur_id_make(LY_DIVIDER), root, GISHUR_AXIS_HORIZONTAL,
                   gishur_size_grow(0.0f, 0.0f), gishur_size_fixed(1.0f), gishur_edges_all(0.0f), 0.0f);
    (void)push_spacer(&b, root, gishur_size_fixed(1.0f), gishur_size_fixed(11.0f));

    gishur_node_idx footer = push_box(&b, next_anon_id(&b), root, GISHUR_AXIS_HORIZONTAL,
                                      gishur_size_grow(0.0f, 0.0f), gishur_size_fixed(30.0f),
                                      gishur_edges_all(0.0f), 0.0f);
    push_button_node(&b, footer, USE_DEFAULT, "Use default", 112.0f, 30.0f);
    (void)push_spacer(&b, footer, gishur_size_grow(0.0f, 0.0f), gishur_size_fixed(1.0f));
    gishur_node_idx actions = push_box(&b, next_anon_id(&b), footer, GISHUR_AXIS_HORIZONTAL,
                                       gishur_size_fit(0.0f, 0.0f), gishur_size_fixed(30.0f),
                                       gishur_edges_all(0.0f), 10.0f);
    push_button_node(&b, actions, CANCEL, "Cancel", 82.0f, 30.0f);
    push_button_node(&b, actions, SAVE, "Save", 82.0f, 30.0f);

    if (s->open) {
        build_popover_layout(&b, root, trigger, s);
    }

    if (b.status != GISHUR_OK) {
        gishur_frame_abort(s->layout);
        return b.status;
    }
    return gishur_frame_commit(s->layout, out_frame);
}

static bool find_box(const gishur_frame *layout, uint64_t id, struct control_box *out) {
    gishur_box box;
    if (!gishur_frame_find_box(layout, gishur_id_make(id), NULL, &box)) {
        return false;
    }
    *out = (struct control_box){box.x, box.y, box.width, box.height};
    return true;
}

static void publish_controls(struct studio *s, const gishur_frame *layout) {
    struct control_box next[CONTROL_COUNT] = {0};
    for (enum control id = DROPDOWN; id <= SAVE; id++) {
        (void)find_box(layout, (uint64_t)id, &next[id]);
    }
    if (s->open) {
        int visible = s->item_count < MAX_VISIBLE ? s->item_count : MAX_VISIBLE;
        for (int i = 0; i < visible; i++) {
            int idx = s->scroll + i;
            if (idx >= 0 && idx < s->item_count) {
                (void)find_box(layout, (uint64_t)(LY_MENU_ROW_BASE + idx), &next[ITEM_FIRST + i]);
            }
        }
    }
    struct control_box menu = {0};
    (void)find_box(layout, LY_MENU_BOX, &menu);
    memcpy(s->controls, next, sizeof(s->controls));
    s->menu_box = menu;
}

static umber_command *rect(struct studio *s, umber_kind kind, float x, float y, float w, float h,
                           float r, uint32_t color) {
    umber_command *c = &s->commands[s->count++];
    *c = (umber_command){.kind = (uint16_t)kind, .x = x, .y = y, .w = w, .h = h, .colour = color,
                         .radii = {r, r, r, r}};
    return c;
}

static void outline(struct studio *s, struct control_box b, float radius, uint32_t color) {
    rect(s, UMBER_BORDER, b.x, b.y, b.w, b.h, radius, color)->p[0] = 1.0f;
}

static const char *fit_text(struct studio *s, umber *g, float scale, float size, float max_w, const char *text) {
    if (!g || scale <= 0.0f || s->text_used >= 24) {
        return text;
    }
    char clean[DRAW_TEXT_CAP];
    size_t len = 0;
    for (; text[len] != '\0' && len < sizeof(clean) - 1; len++) {
        char ch = text[len];
        clean[len] = (ch == '\r' || ch == '\n') ? ' ' : ch;
    }
    clean[len] = '\0';

    char *dst = s->draw_text[s->text_used++];
    float limit = fmaxf(10.0f, max_w - 2.0f);
    if (umber_ellipsize(g, clean, (uint32_t)len, size * scale, 400, 0, limit * scale,
                        UMBER_ELLIPSIZE_END, dst, sizeof(s->draw_text[0]), NULL)) {
        return dst;
    }
    memcpy(dst, clean, len + 1);
    return dst;
}

static void label(struct studio *s, const char *text, float x, float y, float w, float size, uint32_t color) {
    umber_command *c = rect(s, UMBER_TEXT, x, y, w, size * 1.45f, 0.0f, color);
    c->text = text;
    c->length = (uint32_t)strlen(text);
    c->p[0] = size;
    c->p[1] = 400.0f;
}

static void label_node(struct studio *s, const gishur_frame *layout, uint64_t id,
                       const char *text, float min_w, float size, uint32_t color) {
    gishur_node_idx idx = gishur_node_idx_invalid();
    gishur_box box;
    if (!gishur_frame_find_box(layout, gishur_id_make(id), &idx, &box)) {
        return;
    }
    gishur_paragraph_result para;
    float width = fmaxf(box.width + 2.0f, min_w);
    if (gishur_frame_find_paragraph(layout, idx, &para)) {
        width = fmaxf(width, para.width + 2.0f);
    }
    label(s, text, box.x, box.y, width, size, color);
}

static void button(struct studio *s, const gishur_frame *layout, struct chrome c, enum control id,
                   const char *text, bool primary) {
    struct control_box b = s->controls[id];
    if (b.w <= 0.0f) {
        return;
    }
    bool hovered = !s->open && s->hover == id && (!s->pressed || s->pressed == id);
    bool down = !s->open && s->pressed == id && s->hover == id;
    uint32_t fill = primary ? (hovered || down ? c.tint_hover : c.tint) :
                    down ? c.selected : hovered ? c.hover : c.button;
    uint32_t border = s->focus == id ? c.focus :
                      primary || down ? c.tint :
                      hovered ? c.hover_border : c.border;
    rect(s, UMBER_FILL, b.x, b.y, b.w, b.h, 5.0f, fill);
    outline(s, b, 5.0f, border);

    struct control_box tb = {0};
    float tx = b.x + 8.0f;
    float ty = b.y + (b.h - 13.0f * 1.45f) * 0.5f;
    float tw = b.w - 12.0f;
    if (find_box(layout, (uint64_t)(LY_BTN_TEXT_BASE + (int)id), &tb)) {
        tx = fmaxf(b.x + 4.0f, tb.x);
        ty = tb.y;
        tw = fmaxf(b.x + b.w - 2.0f - tx, tb.w + 2.0f);
    }
    label(s, text, tx, ty, tw, 13.0f,
          primary ? (s->light ? OPAQUE(0xffffffU) : OPAQUE(0x172032U)) : c.ink);
}

static void draw_menu_popover(struct studio *s, const gishur_frame *layout, umber *graphics,
                              float scale, struct chrome c) {
    if (!s->open || s->menu_box.w <= 0.0f) {
        return;
    }
    struct control_box menu = s->menu_box;
    umber_command *shadow = rect(s, UMBER_SHADOW, menu.x, menu.y + 4.0f, menu.w, menu.h, 7.0f,
                                 s->light ? 0x26000000U : 0x55000000U);
    shadow->p[0] = 10.0f;
    rect(s, UMBER_FILL, menu.x, menu.y, menu.w, menu.h, 7.0f, c.menu_bg);
    outline(s, menu, 7.0f, c.hover_border);

    uint16_t row_clip = 0U;
    struct control_box vp = {0};
    if (find_box(layout, LY_MENU_VIEWPORT, &vp)) {
        int32_t vp_clip[4] = {0};
        umber_snap_clip(vp.x, vp.y, vp.w, vp.h, s->scale_x, s->scale_y, vp_clip);
        if (vp_clip[2] > 0 && vp_clip[3] > 0) {
            vp_clip[0] += (int32_t)lroundf(s->origin_x);
            vp_clip[1] += (int32_t)lroundf(s->origin_y);
            memcpy(s->clips, vp_clip, sizeof(vp_clip));
            s->clip_count = 1U;
            row_clip = 1U;
        }
    }

    struct depose_snap_ctx snap_ctx = {0};
    gishur_hit_config hcfg = make_hit_config(s, &snap_ctx);
    for (int idx = 0; idx < s->item_count; idx++) {
        gishur_node_idx row_node = gishur_node_idx_invalid();
        gishur_box rbox;
        if (!gishur_frame_find_box(layout, gishur_id_make((uint64_t)(LY_MENU_ROW_BASE + idx)),
                                   &row_node, &rbox)) {
            continue;
        }
        if (s->layout && !gishur_ctx_node_visible_rect(s->layout, row_node, &hcfg, NULL)) {
            continue;
        }
        if (rbox.width <= 0.0f || s->count + 5U >= (uint32_t)(sizeof(s->commands) / sizeof(s->commands[0]))) {
            continue;
        }
        const struct item *it = &s->items[idx];
        int slot = idx - s->scroll;
        bool is_sel = idx == s->selected;
        bool is_hov = (slot >= 0 && slot < MAX_VISIBLE) && s->hover == (enum control)(ITEM_FIRST + slot);
        if (is_sel || is_hov) {
            umber_command *bg = rect(s, UMBER_FILL, rbox.x, rbox.y, rbox.width, rbox.height, 5.0f,
                                     is_sel ? c.selected : c.hover);
            bg->clip = row_clip;
        }
        if (is_sel) {
            umber_command *bar = rect(s, UMBER_FILL, rbox.x + 4.0f, rbox.y + 8.0f, 3.0f, rbox.height - 16.0f,
                                      1.5f, c.tint);
            bar->clip = row_clip;
        }
        struct control_box t1b = {0};
        struct control_box t2b = {0};
        if (find_box(layout, (uint64_t)(LY_MENU_TITLE_BASE + idx), &t1b)) {
            const char *t1 = fit_text(s, graphics, scale, 12.5f, t1b.w - 6.0f, it->title);
            label(s, t1, t1b.x, t1b.y, t1b.w, 12.5f, c.ink);
            s->commands[s->count - 1U].clip = row_clip;
        }
        if (find_box(layout, (uint64_t)(LY_MENU_SUB_BASE + idx), &t2b)) {
            const char *t2 = fit_text(s, graphics, scale, 10.5f, t2b.w - 6.0f, it->subtitle);
            label(s, t2, t2b.x, t2b.y, t2b.w, 10.5f, it->available ? c.quiet : c.warn);
            s->commands[s->count - 1U].clip = row_clip;
        }
    }

    struct control_box track = {0};
    if (s->item_count > MAX_VISIBLE && find_box(layout, LY_SCROLL_TRACK, &track)) {
        float thumb_h = fmaxf(20.0f, track.h * ((float)MAX_VISIBLE / (float)s->item_count));
        float max_scroll = (float)(s->item_count - MAX_VISIBLE);
        float thumb_y = track.y + (track.h - thumb_h) * ((float)s->scroll / max_scroll);
        rect(s, UMBER_FILL, track.x, thumb_y, track.w, thumb_h, 2.0f, c.hover_border);
    }
}

static void draw_status_card(struct studio *s, const gishur_frame *layout, umber *graphics,
                             float scale, struct chrome c, const struct item *cur) {
    struct control_box card = {0};
    if (find_box(layout, LY_CARD, &card)) {
        rect(s, UMBER_FILL, card.x, card.y, card.w, card.h, 6.0f, c.button);
        outline(s, card, 6.0f, c.border);
    }
    struct control_box dot = {0};
    if (find_box(layout, LY_STATUS_DOT, &dot)) {
        rect(s, UMBER_FILL, dot.x, dot.y, dot.w, dot.h, 4.0f, cur->available ? c.ok : c.warn);
    }

    char status_buf[MAX_TEXT];
    if (cur->is_default) {
        snprintf(status_buf, sizeof(status_buf), "%s", cur->subtitle);
    } else if (cur->available) {
        snprintf(status_buf, sizeof(status_buf), "Ready · %s", cur->title);
    } else {
        snprintf(status_buf, sizeof(status_buf), "Unavailable · device not connected");
    }
    struct control_box sbox = {0};
    if (find_box(layout, LY_STATUS_TEXT, &sbox)) {
        const char *status_line = fit_text(s, graphics, scale, 12.5f, sbox.w - 4.0f, status_buf);
        label(s, status_line, sbox.x, sbox.y, sbox.w, 12.5f, c.ink);
    }

    char device_buf[MAX_TEXT];
    if (cur->is_default) {
        snprintf(device_buf, sizeof(device_buf), "Device: @DEFAULT_SOURCE@");
    } else {
        snprintf(device_buf, sizeof(device_buf), "Device: %s", cur->name);
    }
    struct control_box dbox = {0};
    if (find_box(layout, LY_DEVICE_TEXT, &dbox)) {
        const char *device_line = fit_text(s, graphics, scale, 11.5f, dbox.w - 4.0f, device_buf);
        label(s, device_line, dbox.x, dbox.y, dbox.w, 11.5f, c.quiet);
    }
}

static void compute_viewport_transform(int pixel_w, int pixel_h, float surface_sx, float surface_sy,
                                       float *ui_sx, float *ui_sy, float *origin_x, float *origin_y) {
    float sx = positive_scale(surface_sx);
    float sy = positive_scale(surface_sy);
    int pw = pixel_w > 0 ? pixel_w : PICKER_WIDTH;
    int ph = pixel_h > 0 ? pixel_h : PICKER_HEIGHT;
    double logical_w = (double)pw / (double)sx;
    double logical_h = (double)ph / (double)sy;
    double fit_x = logical_w / (double)PICKER_WIDTH;
    double fit_y = logical_h / (double)PICKER_HEIGHT;
    if (fabs(fit_x - 1.0) < 1e-4 && fabs(fit_y - 1.0) < 1e-4) {
        *ui_sx = sx;
        *ui_sy = sy;
        *origin_x = 0.0f;
        *origin_y = 0.0f;
        return;
    }
    double fit = fit_x < fit_y ? fit_x : fit_y;
    *ui_sx = (float)(fit * (double)sx);
    *ui_sy = (float)(fit * (double)sy);
    if (fabs(fit_x - fit_y) <= 1e-4 * fmax(fit_x, fit_y)) {
        *origin_x = 0.0f;
        *origin_y = 0.0f;
        return;
    }
    float logical_ox = (float)((logical_w - (double)PICKER_WIDTH * fit) * 0.5);
    float logical_oy = (float)((logical_h - (double)PICKER_HEIGHT * fit) * 0.5);
    *origin_x = umber_snap_edge(logical_ox, sx);
    *origin_y = umber_snap_edge(logical_oy, sy);
}

umber_frame studio_frame(struct studio *s, umber *graphics, int pixel_w, int pixel_h,
                         float scale_x, float scale_y, double now) {
    (void)now;
    s->count = 0;
    s->clip_count = 0;
    memset(s->clips, 0, sizeof(s->clips));
    s->text_used = 0;

    compute_viewport_transform(pixel_w, pixel_h, scale_x, scale_y,
                               &s->scale_x, &s->scale_y, &s->origin_x, &s->origin_y);
    float scalar_scale = fminf(s->scale_x, s->scale_y);
    struct chrome c = chrome(s->light);
    const struct item *cur = &s->items[s->selected];

    gishur_frame layout = {0};
    if (solve_picker_layout(s, graphics, scalar_scale, &layout) == GISHUR_OK) {
        publish_controls(s, &layout);
    } else if (s->layout) {
        layout = gishur_committed_frame(s->layout);
    }
    if (layout.node_count == 0U) {
        return (umber_frame){.clear = c.background};
    }

    label_node(s, &layout, LY_TITLE, "Dictation microphone", 380.0f, 21.0f, c.ink);
    label_node(s, &layout, LY_SUBTITLE, "Applies to the next recording", 492.0f, 12.5f, c.quiet);
    label_node(s, &layout, LY_SECTION, "Input source", 200.0f, 13.0f, c.quiet);

    struct control_box trigger = s->controls[DROPDOWN];
    bool trig_hover = s->hover == DROPDOWN && (!s->pressed || s->pressed == DROPDOWN);
    uint32_t trig_fill = s->open ? c.selected : trig_hover ? c.hover : c.button;
    uint32_t trig_border = s->open ? c.tint :
                           s->focus == DROPDOWN ? c.focus :
                           trig_hover ? c.hover_border : c.border;
    rect(s, UMBER_FILL, trigger.x, trigger.y, trigger.w, trigger.h, 6.0f, trig_fill);
    outline(s, trigger, 6.0f, trig_border);

    struct control_box tbox = {0};
    if (find_box(&layout, LY_TRIGGER_TEXT, &tbox)) {
        const char *trigger_text = fit_text(s, graphics, scalar_scale, 13.5f, tbox.w - 4.0f, cur->title);
        label(s, trigger_text, tbox.x, tbox.y, tbox.w, 13.5f, c.ink);
    }
    label_node(s, &layout, LY_CHEVRON, s->open ? "^" : "v", 18.0f, 13.5f, c.quiet);

    draw_status_card(s, &layout, graphics, scalar_scale, c, cur);

    struct control_box hbox = {0};
    if (find_box(&layout, LY_HINT, &hbox)) {
        const char *hint = fit_text(s, graphics, scalar_scale, 11.5f, hbox.w, s->config_hint);
        label(s, hint, hbox.x, hbox.y, hbox.w, 11.5f, c.quiet);
    }

    struct control_box div = {0};
    if (find_box(&layout, LY_DIVIDER, &div)) {
        rect(s, UMBER_FILL, div.x, div.y, div.w, div.h, 0.0f, c.border);
    }
    button(s, &layout, c, USE_DEFAULT, "Use default", false);
    button(s, &layout, c, CANCEL, "Cancel", false);
    button(s, &layout, c, SAVE, "Save", true);
    draw_menu_popover(s, &layout, graphics, scalar_scale, c);

    for (uint32_t i = 0; i < s->count; i++) {
        umber_command *cmd = &s->commands[i];
        if (cmd->kind == UMBER_FILL || cmd->kind == UMBER_BORDER ||
            cmd->kind == UMBER_GRADIENT || cmd->kind == UMBER_SHADOW) {
            umber_rect r = snap_ui_rect(s, cmd->x, cmd->y, cmd->w, cmd->h);
            cmd->x = r.x;
            cmd->y = r.y;
            cmd->w = r.w;
            cmd->h = r.h;
        } else {
            cmd->x = umber_snap_edge(cmd->x, s->scale_x) + s->origin_x;
            cmd->y = umber_snap_edge(cmd->y, s->scale_y) + s->origin_y;
            cmd->w *= s->scale_x;
            cmd->h *= s->scale_y;
        }
        for (int corner = 0; corner < 4; corner++) {
            cmd->radii[corner] *= scalar_scale;
        }
        if (cmd->kind == UMBER_TEXT || cmd->kind == UMBER_SHADOW || cmd->kind == UMBER_BORDER) {
            cmd->p[0] *= scalar_scale;
        }
    }
    return (umber_frame){.commands = s->commands, .count = s->count, .clear = c.background,
                         .clips = s->clip_count ? s->clips : NULL, .clip_count = s->clip_count};
}

umber *studio_graphics(umber_backend *backend, char *why, size_t capacity) {
    const char *path = getenv("DEPOSE_INDICATOR_FONT");
    char font[4096];
    long index = 0;
    if (!path) {
        FILE *match = popen("fc-match -f '%{file}\\t%{index}\\n' sans-serif", "r");
        if (match) {
            if (fgets(font, sizeof(font), match)) {
                char *tab = strrchr(font, '\t');
                if (tab) {
                    *tab = '\0';
                    index = strtol(tab + 1, NULL, 10);
                    path = font;
                }
            }
            pclose(match);
        }
    }
    if (!path) {
        snprintf(why, capacity, "Cannot find a font for microphone picker");
        return NULL;
    }
    umber_face face = {.path = path, .index = (int)index, .weight = 400};
    return umber_open(backend, &face, 1, why, capacity);
}

static bool write_ppm(const char *path, umber_target *target, int width, int height) {
    size_t size = (size_t)width * (size_t)height * 4;
    uint8_t *rgba = malloc(size);
    if (!rgba) {
        return false;
    }
    bool result = false;
    if (umber_target_read(target, rgba, size)) {
        FILE *file = fopen(path, "wb");
        if (file) {
            result = fprintf(file, "P6\n%d %d\n255\n", width, height) > 0;
            for (size_t i = 0; i < size && result; i += 4) {
                result = fwrite(rgba + i, 1, 3, file) == 3;
            }
            if (fclose(file) != 0) {
                result = false;
            }
        }
    }
    free(rgba);
    return result;
}

static int offscreen(struct studio *s, const char *path, int width, int height, float display_scale) {
    int result = 1;
    char why[512] = "";
    const umber_vulkan_options options = {.frames_in_flight = 1, .validation = true, .cpu_retry = true};
    umber_backend *backend = umber_vulkan_open(&options, why, sizeof(why));
    umber *graphics = backend ? studio_graphics(backend, why, sizeof(why)) : NULL;
    umber_target *target = graphics ? umber_offscreen_target(backend, width, height, why, sizeof(why)) : NULL;
    if (target) {
        umber_frame frame = studio_frame(s, graphics, width, height, display_scale, display_scale, 0.0);
        umber_record record;
        umber_target_capture(target);
        bool drawn = umber_draw(graphics, target, &frame, &record) && umber_finish(graphics, &record);
        bool written = drawn && write_ppm(path, target, width, height);
        umber_target_close(target);
        target = NULL;
        uint32_t errors = 0, warnings = 0;
        umber_vulkan_validation(backend, &errors, &warnings);
        if (drawn) {
            fprintf(stderr, "Vulkan errors=%u warnings=%u texts_past_box=%u\n",
                    errors, warnings, record.texts_past_box);
        }
        result = !written || errors || (drawn && record.texts_past_box);
    } else {
        fprintf(stderr, "Microphone picker: %s\n", why);
    }
    umber_target_close(target);
    umber_close(graphics);
    umber_backend_close(backend);
    return result;
}

static struct json_object *member(struct json_object *object, const char *name) {
    struct json_object *value = NULL;
    if (object) {
        json_object_object_get_ex(object, name, &value);
    }
    return value;
}

static const char *jstr(struct json_object *object, const char *name, const char *fallback) {
    struct json_object *value = member(object, name);
    return json_object_is_type(value, json_type_string) ? json_object_get_string(value) : fallback;
}

static void populate(struct studio *s, struct json_object *options) {
    const char *configured = jstr(options, "configured", NULL);
    const char *def_name = jstr(options, "default_source", NULL);
    const char *config_path = jstr(options, "config_path", NULL);
    if (config_path && *config_path) {
        snprintf(s->config_hint, sizeof(s->config_hint), "Config: %s", config_path);
    } else {
        snprintf(s->config_hint, sizeof(s->config_hint), "Saves to config.toml");
    }

    const char *def_desc = NULL;
    struct json_object *sources = member(options, "sources");
    if (json_object_is_type(sources, json_type_array)) {
        size_t n = json_object_array_length(sources);
        for (size_t i = 0; i < n; i++) {
            struct json_object *entry = json_object_array_get_idx(sources, i);
            const char *name = jstr(entry, "name", NULL);
            if (name && def_name && strcmp(name, def_name) == 0) {
                def_desc = jstr(entry, "description", name);
                break;
            }
        }
    }

    struct item *first = &s->items[s->item_count++];
    first->is_default = true;
    first->available = true;
    snprintf(first->title, sizeof(first->title), "System default");
    if (def_desc && *def_desc) {
        snprintf(first->subtitle, sizeof(first->subtitle), "Follows system default · %s", def_desc);
    } else {
        snprintf(first->subtitle, sizeof(first->subtitle), "Follows the current system default input");
    }

    bool found_configured = configured == NULL;
    if (json_object_is_type(sources, json_type_array)) {
        size_t n = json_object_array_length(sources);
        for (size_t i = 0; i < n && s->item_count < MAX_ITEMS - 1; i++) {
            struct json_object *entry = json_object_array_get_idx(sources, i);
            const char *name = jstr(entry, "name", NULL);
            if (!name || !*name) {
                continue;
            }
            const char *desc = jstr(entry, "description", name);
            bool is_def = json_object_get_boolean(member(entry, "is_default"));
            struct item *it = &s->items[s->item_count];
            it->is_default = false;
            it->available = true;
            snprintf(it->name, sizeof(it->name), "%s", name);
            snprintf(it->title, sizeof(it->title), "%s", desc);
            if (is_def) {
                snprintf(it->subtitle, sizeof(it->subtitle), "%s · system default", name);
            } else {
                snprintf(it->subtitle, sizeof(it->subtitle), "%s", name);
            }
            if (configured && strcmp(name, configured) == 0) {
                s->selected = s->item_count;
                found_configured = true;
            }
            s->item_count++;
        }
    }

    if (configured && !found_configured && s->item_count < MAX_ITEMS) {
        struct item *it = &s->items[s->item_count];
        it->is_default = false;
        it->available = false;
        snprintf(it->name, sizeof(it->name), "%s", configured);
        snprintf(it->title, sizeof(it->title), "%s (unavailable)", configured);
        snprintf(it->subtitle, sizeof(it->subtitle), "%s · not currently connected", configured);
        s->selected = s->item_count;
        s->item_count++;
    }
    reveal_selected(s);
}

int main(int argc, char **argv) {
    struct studio s = {.running = true, .focus = DROPDOWN};
    struct json_object *options = NULL;
    const char *output = NULL, *scheme = NULL;
    int width = PICKER_WIDTH, height = PICKER_HEIGHT;
    float display_scale = 1.0f;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--open") == 0) {
            s.open = true;
            continue;
        }
        if (i + 1 == argc) {
            goto usage;
        }
        if (strcmp(argv[i], "--offscreen-ppm") == 0) {
            output = argv[++i];
        } else if (strcmp(argv[i], "--scheme") == 0) {
            scheme = argv[++i];
            if (strcmp(scheme, "dark") != 0 && strcmp(scheme, "light") != 0) {
                goto usage;
            }
        } else if (strcmp(argv[i], "--size") == 0) {
            char extra = 0;
            if (sscanf(argv[++i], "%dx%d%c", &width, &height, &extra) != 2 ||
                width < 1 || width > 8192 || height < 1 || height > 8192) {
                goto usage;
            }
        } else if (strcmp(argv[i], "--scale") == 0) {
            char *end = NULL;
            display_scale = strtof(argv[++i], &end);
            if (!end || *end != '\0' || !isfinite(display_scale) || display_scale < 0.25f || display_scale > 8.0f) {
                goto usage;
            }
        } else if (!options && strcmp(argv[i], "--options") == 0) {
            options = json_tokener_parse(argv[++i]);
            if (!json_object_is_type(options, json_type_object)) {
                goto usage;
            }
        } else {
            goto usage;
        }
    }

    const char *portal = jstr(options, "portal_scheme", "");
    s.light = scheme ? strcmp(scheme, "light") == 0 : strcmp(portal, "light") == 0;
    populate(&s, options);
    int result = output ? offscreen(&s, output, width, height, display_scale) : studio_window(&s);
    json_object_put(options);
    return result;

usage:
    fprintf(stderr, "Usage: depose-mic-picker [--options JSON] [--offscreen-ppm PATH] [--scheme dark|light] [--open] [--size WxH] [--scale S]\n");
    json_object_put(options);
    return 2;
}
