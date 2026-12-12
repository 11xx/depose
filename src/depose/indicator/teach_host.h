#ifndef DEPOSE_TEACH_HOST_H
#define DEPOSE_TEACH_HOST_H

#include <SDL3/SDL.h>
#include <json-c/json.h>
#include <umber.h>

enum {
    TEACH_WIDTH = 600,
    TEACH_HEIGHT = 640,
    TEACH_MAX_BYTES = 4 * 1024 * 1024,
};

typedef struct teach_host teach_host;

/* Window and graphics are borrowed until close. A NULL window renders offscreen. */
teach_host *teach_host_open(SDL_Window *window, umber *graphics);
void teach_host_close(teach_host *host);
void teach_host_hide(teach_host *host);
bool teach_host_update(teach_host *host, json_object *message);
bool teach_host_draw(teach_host *host, int width, int height, umber_frame *out);
/* Returns an owned protocol message when the interaction requires a response. */
json_object *teach_host_event(teach_host *host, const SDL_Event *event, bool *dirty);

#endif
