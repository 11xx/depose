#ifndef DEPOSE_TEACH_EDIT_H
#define DEPOSE_TEACH_EDIT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <SDL3/SDL.h>
#include <umber.h>

typedef struct teach_edit teach_edit;

teach_edit *te_new(bool multi, bool readonly);
void te_free(teach_edit *e);
bool te_set(teach_edit *e, const char *text);
const char *te_text(teach_edit *e);
/* The caller owns the returned UTF-8 string. Empty selections return NULL. */
char *te_selection(teach_edit *e);
void te_focus(teach_edit *e, bool focused);
/* Layout and pointer coordinates are absolute physical pixels. */
void te_layout(teach_edit *e, umber *g, float x, float y, float w, float h, float scale);

enum { TE_HANDLED = 1, TE_CHANGED = 2, TE_SELECTED = 4 };
int te_event(teach_edit *e, const SDL_Event *event, float px, float py);
/* Submit the returned commands before mutating or freeing the editor. */
size_t te_draw(teach_edit *e, umber_command *out, size_t cap, uint32_t ink,
               uint32_t wash, uint32_t accent, const char *placeholder, const char *highlight);

#endif
