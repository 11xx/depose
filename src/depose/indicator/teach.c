#define _GNU_SOURCE
#include "teach_host.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <umber-shell/host.h>
#include <umber-shell/plat.h>
#include <unistd.h>
#include <wayland-client.h>

typedef struct canvas_buffer {
    struct wl_buffer *buffer;
    void *pixels;
    size_t bytes;
    bool busy;
    bool *deferred;
} canvas_buffer;

typedef struct app {
    SDL_Window *window;
    SDL_Surface *canvas;
    umber *graphics;
    umber_cpu *renderer;
    teach_host *host;
    bool visible;
    struct wl_shm *shm;
    canvas_buffer buffers[3];
    bool deferred;
} app;

typedef struct reader {
    int fd;
    Uint32 event;
    SDL_Semaphore *slots;
    atomic_bool done;
} reader;

static bool fonts(app *a) {
    ush_font_discover_config config = {.sans_family = "sans-serif"};
    ush_font_set set = {0};
    if (ush_fonts_discover(&config, &set) != USH_OK) {
        return false;
    }
    /* Keep script and symbol fallback in the sans group. Only headings and
     * controls need alternate weights in the resident font set. */
    umber_face faces[UMBER_MAX_FACES];
    int count = 0;
    for (size_t i = 0; i < set.count && count < UMBER_MAX_FACES; ++i) {
        umber_face face = set.faces[i];
        if (face.family == USH_FONT_FAMILY_MONO) {
            continue;
        }
        if (face.family == USH_FONT_FAMILY_SANS || face.weight == 400) {
            faces[count++] = face;
        }
    }
    char why[256];
    if (count) {
        a->graphics = umber_open(NULL, faces, count, why, sizeof why);
        a->renderer = umber_cpu_open(faces, count, why, sizeof why);
    }
    ush_font_set_deinit(&set);
    return a->graphics && a->renderer;
}

/* The opaque editor is already rasterized. Presenting those pixels directly
 * avoids allocating a graphics context and shader cache for a hidden window. */
static void global(void *data, struct wl_registry *registry, uint32_t name, const char *interface, uint32_t version) {
    (void)version;
    app *a = data;
    if (!a->shm && !strcmp(interface, wl_shm_interface.name)) {
        a->shm = wl_registry_bind(registry, name, &wl_shm_interface, 1);
    }
}

static void removed(void *data, struct wl_registry *registry, uint32_t name) {
    (void)data;
    (void)registry;
    (void)name;
}

static bool presentation(app *a) {
    if (strcmp(SDL_GetCurrentVideoDriver(), "wayland")) {
        return SDL_GetWindowSurface(a->window) != NULL;
    }
    static const struct wl_registry_listener listener = {global, removed};
    SDL_PropertiesID props = SDL_GetWindowProperties(a->window);
    struct wl_display *display = SDL_GetPointerProperty(props, SDL_PROP_WINDOW_WAYLAND_DISPLAY_POINTER, NULL);
    struct wl_registry *registry = display ? wl_display_get_registry(display) : NULL;
    if (!registry) {
        return false;
    }
    wl_registry_add_listener(registry, &listener, a);
    int status = wl_display_roundtrip(display);
    wl_registry_destroy(registry);
    return status >= 0 && a->shm;
}

static void drop_buffer(canvas_buffer *b) {
    if (b->buffer) {
        wl_buffer_destroy(b->buffer);
        munmap(b->pixels, b->bytes);
        *b = (canvas_buffer){0};
    }
}

static void released(void *data, struct wl_buffer *buffer) {
    (void)buffer;
    canvas_buffer *b = data;
    b->busy = false;
    if (*b->deferred) {
        *b->deferred = false;
        SDL_Event event = {.type = SDL_EVENT_WINDOW_EXPOSED};
        SDL_PushEvent(&event);
    }
}

static bool prepare_buffer(app *a, canvas_buffer *b, int width, int height) {
    static const struct wl_buffer_listener listener = {released};
    size_t bytes = (size_t)width * height * 4;
    int fd = memfd_create("depose-window", MFD_CLOEXEC);
    if (fd < 0) {
        return false;
    }
    if (!ftruncate(fd, (off_t)bytes)) {
        struct wl_shm_pool *pool = wl_shm_create_pool(a->shm, fd, (int)bytes);
        if (pool) {
            b->pixels = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            if (b->pixels != MAP_FAILED) {
                b->buffer = wl_shm_pool_create_buffer(pool, 0, width, height, width * 4, WL_SHM_FORMAT_XRGB8888);
                if (b->buffer) {
                    b->bytes = bytes;
                    b->deferred = &a->deferred;
                    wl_buffer_add_listener(b->buffer, &listener, b);
                } else {
                    munmap(b->pixels, bytes);
                }
            }
            wl_shm_pool_destroy(pool);
        }
    }
    close(fd);
    return b->buffer != NULL;
}

static bool present(app *a) {
    SDL_PropertiesID props = SDL_GetWindowProperties(a->window);
    struct wl_surface *surface = SDL_GetPointerProperty(props, SDL_PROP_WINDOW_WAYLAND_SURFACE_POINTER, NULL);
    SDL_Surface *canvas = a->canvas;
    for (size_t i = 0; i < 3; ++i) {
        canvas_buffer *b = &a->buffers[i];
        if (b->busy) {
            continue;
        }
        if (!surface || (!b->buffer && !prepare_buffer(a, b, canvas->w, canvas->h)) ||
            !SDL_ConvertPixels(canvas->w, canvas->h, canvas->format, canvas->pixels, canvas->pitch,
                               SDL_PIXELFORMAT_XRGB8888, b->pixels, canvas->pitch)) {
            return false;
        }
        b->busy = true;
        wl_surface_attach(surface, b->buffer, 0, 0);
        wl_surface_damage(surface, 0, 0, INT_MAX, INT_MAX);
        wl_surface_commit(surface);
        return true;
    }
    a->deferred = true;
    return true;
}

static void clear_buffers(app *a) {
    a->deferred = false;
    for (size_t i = 0; i < 3; ++i) {
        drop_buffer(&a->buffers[i]);
    }
}

static bool render(app *a) {
    SDL_Surface *surface = a->visible && !a->shm ? SDL_GetWindowSurface(a->window) : NULL;
    if (a->visible && !surface && !a->shm) {
        return false;
    }
    int width = surface ? surface->w : TEACH_WIDTH;
    int height = surface ? surface->h : TEACH_HEIGHT;
    if (a->visible && a->shm && !SDL_GetWindowSizeInPixels(a->window, &width, &height)) {
        return false;
    }
    if (width < 1 || width > 8192 || height < 1 || height > 8192) {
        return false;
    }
    if (!a->canvas || a->canvas->w != width || a->canvas->h != height) {
        clear_buffers(a);
        SDL_DestroySurface(a->canvas);
        a->canvas = SDL_CreateSurface(width, height, SDL_PIXELFORMAT_RGBA32);
        if (!a->canvas || a->canvas->pitch != width * 4 || !SDL_SetSurfaceBlendMode(a->canvas, SDL_BLENDMODE_NONE)) {
            return false;
        }
    }
    umber_frame frame = {0};
    if (!teach_host_draw(a->host, width, height, &frame) ||
        !umber_cpu_draw(a->renderer, &frame, a->canvas->pixels, width, height)) {
        return false;
    }
    if (a->shm && a->visible) {
        return present(a);
    }
    return !surface || (SDL_BlitSurface(a->canvas, NULL, surface, NULL) && SDL_UpdateWindowSurface(a->window));
}

static json_object *parse(const char *line) {
    json_tokener *parser = json_tokener_new_ex(16);
    if (!parser) {
        return NULL;
    }
    json_tokener_set_flags(parser, JSON_TOKENER_STRICT | JSON_TOKENER_VALIDATE_UTF8);
    json_object *message = json_tokener_parse_ex(parser, line, (int)strlen(line));
    json_tokener_free(parser);
    if (!json_object_is_type(message, json_type_object)) {
        json_object_put(message);
        return NULL;
    }
    return message;
}

/* A bounded queue keeps the socket draining while SDL presents or sends edits.
 * Only the SDL thread touches controls, native input and window surfaces. */
static int SDLCALL receive(void *data) {
    reader *r = data;
    int input = fcntl(r->fd, F_DUPFD_CLOEXEC, 0);
    FILE *stream = input >= 0 ? fdopen(input, "r") : NULL;
    if (!stream && input >= 0) {
        close(input);
    }
    char *line = malloc(TEACH_MAX_BYTES + 1);
    while (!atomic_load(&r->done)) {
        SDL_WaitSemaphore(r->slots);
        if (atomic_load(&r->done)) {
            break;
        }
        SDL_Event event = {.user = {.type = r->event}};
        if (stream && line && fgets(line, TEACH_MAX_BYTES + 1, stream)) {
            if (strchr(line, '\n')) {
                event.user.data1 = parse(line);
            }
            event.user.code = event.user.data1 ? 1 : -1;
            memset(line, 0, strlen(line));
        } else if (!stream || !line || ferror(stream)) {
            event.user.code = -1;
        }
        if (!SDL_PushEvent(&event)) {
            json_object_put(event.user.data1);
            break;
        }
        if (event.user.code <= 0) {
            break;
        }
    }
    free(line);
    if (stream) {
        fclose(stream);
    }
    return 0;
}

static bool send_message(int fd, json_object *message) {
    size_t size;
    const char *data =
        json_object_to_json_string_length(message, JSON_C_TO_STRING_PLAIN | JSON_C_TO_STRING_NOSLASHESCAPE, &size);
    if (!data || size >= TEACH_MAX_BYTES) {
        return false;
    }
    while (size) {
        ssize_t sent = send(fd, data, size, MSG_NOSIGNAL | MSG_MORE);
        if (sent < 0 && errno == EINTR) {
            continue;
        }
        if (sent <= 0) {
            return false;
        }
        data += sent;
        size -= (size_t)sent;
    }
    return send(fd, "\n", 1, MSG_NOSIGNAL) == 1;
}

static bool notify(int fd, const char *name, json_object *epoch) {
    json_object *message = json_object_new_object();
    json_object_object_add(message, "action", json_object_new_string(name));
    if (epoch) {
        json_object_object_add(message, "epoch", json_object_get(epoch));
    }
    bool sent = send_message(fd, message);
    json_object_put(message);
    return sent;
}

static bool apply(app *a, int fd, json_object *message) {
    const char *op = json_object_get_string(json_object_object_get(message, "op"));
    if (!op) {
        return false;
    }
    if (!strcmp(op, "hide")) {
        a->visible = false;
        teach_host_hide(a->host);
        SDL_ClearSurface(a->canvas, 0, 0, 0, 1);
        clear_buffers(a);
        SDL_Surface *surface = a->shm ? NULL : SDL_GetWindowSurface(a->window);
        if (surface) {
            SDL_ClearSurface(surface, 0, 0, 0, 1);
        }
        return SDL_HideWindow(a->window);
    }
    bool show = !strcmp(op, "show");
    if (!show && strcmp(op, "update")) {
        return false;
    }
    if (!show && !a->visible) {
        return true;
    }
    if (show) {
        if (!SDL_ShowWindow(a->window)) {
            return false;
        }
        SDL_RaiseWindow(a->window);
        a->visible = true;
    }
    if (!teach_host_update(a->host, message) || !render(a)) {
        return false;
    }
    return !show || notify(fd, "shown", json_object_object_get(message, "epoch"));
}

static bool event_loop(app *a, reader *r) {
    if (!notify(r->fd, "ready", NULL)) {
        return false;
    }
    SDL_Event event;
    while (SDL_WaitEvent(&event)) {
        if (event.type == r->event) {
            SDL_SignalSemaphore(r->slots);
            if (event.user.code <= 0) {
                return event.user.code == 0;
            }
            bool ok = apply(a, r->fd, event.user.data1);
            json_object_put(event.user.data1);
            if (!ok) {
                return false;
            }
        } else if (a->visible) {
            bool dirty = false;
            json_object *reply = teach_host_event(a->host, &event, &dirty);
            if (reply) {
                bool sent = send_message(r->fd, reply);
                json_object_put(reply);
                if (!sent) {
                    return false;
                }
            }
            if (dirty && !render(a)) {
                return false;
            }
        } else if (event.type == SDL_EVENT_QUIT) {
            return true;
        }
    }
    return false;
}

static bool run(app *a, int fd) {
    struct timeval timeout = {.tv_sec = 2};
    /* Initialize SDL presentation while hidden. Updating the window surface
     * here would attach a buffer before the first requested view. */
    if (setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof timeout) || !presentation(a) ||
        !render(a)) {
        return false;
    }
    reader r = {.fd = fd, .event = SDL_RegisterEvents(1), .slots = SDL_CreateSemaphore(2)};
    SDL_Thread *thread = r.slots && r.event ? SDL_CreateThread(receive, "dictionary-reader", &r) : NULL;
    bool ok = thread && event_loop(a, &r);
    if (thread) {
        atomic_store(&r.done, true);
        shutdown(fd, SHUT_RDWR);
        SDL_SignalSemaphore(r.slots);
        SDL_WaitThread(thread, NULL);
        SDL_Event event;
        while (SDL_PeepEvents(&event, 1, SDL_GETEVENT, r.event, r.event) == 1) {
            json_object_put(event.user.data1);
        }
    }
    SDL_DestroySemaphore(r.slots);
    return ok;
}

static bool snapshot(app *a, const char *path) {
    char *line = malloc(TEACH_MAX_BYTES + 1);
    if (!line) {
        return false;
    }
    json_object *message = fgets(line, TEACH_MAX_BYTES + 1, stdin) ? parse(line) : NULL;
    free(line);
    bool ok = message && teach_host_update(a->host, message) && render(a) && SDL_SavePNG(a->canvas, path);
    json_object_put(message);
    return ok;
}

int main(int argc, char **argv) {
    bool capture = argc == 3 && !strcmp(argv[1], "--render");
    bool recovery = argc == 3 && !strcmp(argv[2], "--recovery");
    int fd = -1;
    if (!capture) {
        if (argc != 2 && !recovery) {
            return EXIT_FAILURE;
        }
        char *end = NULL;
        long number = strtol(argv[1], &end, 10);
        if (!*argv[1] || *end || number < 0 || number > INT_MAX) {
            return EXIT_FAILURE;
        }
        fd = (int)number;
        if (fcntl(fd, F_SETFD, FD_CLOEXEC) < 0) {
            return EXIT_FAILURE;
        }
    }
    app a = {0};
    if (!capture) {
        const ush_desktop_app metadata = {
            .name = recovery ? "Dictation history" : "Dictation dictionary",
            .id = recovery ? "depose-dictation-recovery" : "depose-dictionary-helper",
        };
        ush_desktop_prepare(&metadata);
        SDL_SetHint(SDL_HINT_QUIT_ON_LAST_WINDOW_CLOSE, "0");
        if (!SDL_Init(SDL_INIT_VIDEO)) {
            return EXIT_FAILURE;
        }
        if (!strcmp(SDL_GetCurrentVideoDriver(), "x11")) {
            SDL_SetHint(SDL_HINT_FRAMEBUFFER_ACCELERATION, "0");
        }
        a.window = SDL_CreateWindow(metadata.name, TEACH_WIDTH, TEACH_HEIGHT,
                                    SDL_WINDOW_HIDDEN | SDL_WINDOW_HIGH_PIXEL_DENSITY | SDL_WINDOW_BORDERLESS);
    }
    bool ok = (capture || a.window) && fonts(&a);
    if (ok) {
        a.host = teach_host_open(a.window, a.graphics);
        ok = a.host && (capture ? snapshot(&a, argv[2]) : run(&a, fd));
    }
    teach_host_close(a.host);
    clear_buffers(&a);
    if (a.shm) {
        wl_shm_destroy(a.shm);
    }
    SDL_DestroySurface(a.canvas);
    umber_cpu_close(a.renderer);
    umber_close(a.graphics);
    if (!capture) {
        close(fd);
        SDL_DestroyWindow(a.window);
        SDL_Quit();
    }
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
