/* A private Settings portal exposing either version of the read method. */
#include <assert.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <systemd/sd-bus.h>
#include <unistd.h>

#define SERVICE "org.freedesktop.portal.Desktop"
#define PATH "/org/freedesktop/portal/desktop"
#define INTERFACE "org.freedesktop.portal.Settings"
#define APPEARANCE "org.freedesktop.appearance"
#define KEY "color-scheme"

static int read_scheme(sd_bus_message *message, void *data, sd_bus_error *error) {
    (void)data;
    (void)error;
    const char *namespace, *key;
    assert(sd_bus_message_read(message, "ss", &namespace, &key) > 0);
    assert(strcmp(namespace, APPEARANCE) == 0 && strcmp(key, KEY) == 0);
    if (sd_bus_message_is_method_call(message, INTERFACE, "ReadOne"))
        return sd_bus_reply_method_return(message, "v", "u", (uint32_t)2);
    return sd_bus_reply_method_return(message, "v", "v", "u", (uint32_t)1);
}

int main(int argc, char **argv) {
    assert(argc == 2);
    static const sd_bus_vtable modern[] = {
        SD_BUS_VTABLE_START(0), SD_BUS_METHOD("ReadOne", "ss", "v", read_scheme, 0),
        SD_BUS_SIGNAL("SettingChanged", "ssv", 0), SD_BUS_VTABLE_END,
    };
    static const sd_bus_vtable legacy[] = {
        SD_BUS_VTABLE_START(0), SD_BUS_METHOD("Read", "ss", "v", read_scheme, 0),
        SD_BUS_SIGNAL("SettingChanged", "ssv", 0), SD_BUS_VTABLE_END,
    };
    sd_bus *bus = NULL;
    assert(sd_bus_open_user(&bus) >= 0);
    const sd_bus_vtable *table = strcmp(argv[1], "legacy") == 0 ? legacy : modern;
    assert(sd_bus_add_object_vtable(bus, NULL, PATH, INTERFACE, table, NULL) >= 0);
    assert(sd_bus_request_name(bus, SERVICE, 0) >= 0);
    setvbuf(stdout, NULL, _IOLBF, 0);
    puts("ready");
    while (1) {
        int result;
        while ((result = sd_bus_process(bus, NULL)) > 0)
            ;
        assert(result == 0);
        struct pollfd fds[] = {{.fd = STDIN_FILENO, .events = POLLIN},
                               {.fd = sd_bus_get_fd(bus), .events = sd_bus_get_events(bus)}};
        assert(poll(fds, 2, 5000) > 0);
        if (!fds[0].revents)
            continue;
        char code;
        if (read(STDIN_FILENO, &code, 1) != 1)
            break;
        const char *key = code == 'x' ? "another-key" : KEY;
        uint32_t scheme = code == 'x' ? 1u : (uint32_t)(code - '0');
        assert(sd_bus_emit_signal(bus, PATH, INTERFACE, "SettingChanged", "ssv",
                                  APPEARANCE, key, "u", scheme) > 0);
        assert(sd_bus_flush(bus) >= 0);
        puts("sent");
    }
    sd_bus_unref(bus);
}
