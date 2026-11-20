"""Single-style, click-through microphone indicator. Runs with the system GTK bindings."""
from __future__ import annotations

from collections import deque
import json
import math
import socket
import sys
import time


def capsule(ctx, x, y, width, height):
    radius = height / 2
    ctx.new_sub_path()
    ctx.arc(x + width - radius, y + radius, radius, -math.pi / 2, math.pi / 2)
    ctx.arc(x + radius, y + radius, radius, math.pi / 2, 3 * math.pi / 2)
    ctx.close_path()


def draw(ctx, width, height, state, levels, seconds):
    x, y = (width - 126) / 2, height - 43
    ctx.set_source_rgba(0.035, 0.035, 0.035, 0.96)
    capsule(ctx, x, y, 126, 42)
    ctx.fill_preserve()
    ctx.set_line_width(1)
    ctx.set_source_rgba(1, 1, 1, .30)
    ctx.stroke()
    ctx.set_source_rgb(.97, .97, .97)
    center = y + 21
    if state == "recording":
        for i, level in enumerate(levels):
            half = min(11, 1.5 + 10 * math.sqrt(max(0, level)))
            pos = x + 27 + 6 * i
            ctx.set_line_width(3)
            ctx.set_line_cap(1)
            ctx.move_to(pos, center - half + 1)
            ctx.line_to(pos, center + half - 1)
            ctx.stroke()
    elif state == "processing":
        for i in range(3):
            radius = 2.5 + (1 + math.sin(seconds * 6 - i * 1.2)) * .8
            ctx.arc(width / 2 + (i - 1) * 10, center, radius, 0, 2 * math.pi)
            ctx.fill()
    elif state == "delivered":
        ctx.set_line_width(2.5)
        ctx.move_to(width / 2 - 8, center)
        ctx.rel_line_to(5, 5)
        ctx.rel_line_to(11, -12)
        ctx.stroke()
    else:
        ctx.set_line_width(2.5)
        ctx.move_to(width / 2, center - 9)
        ctx.rel_line_to(0, 10)
        ctx.stroke()
        ctx.arc(width / 2, center + 7, 1.6, 0, 2 * math.pi)
        ctx.fill()


def run(fd):
    import cairo
    import gi
    gi.require_version("Gtk", "3.0")
    gi.require_version("GtkLayerShell", "0.1")
    from gi.repository import GLib, Gtk, GtkLayerShell, Pango, PangoCairo

    if not Gtk.init_check()[0] or not GtkLayerShell.is_supported():
        return 1
    channel = socket.socket(fileno=fd)
    channel.setblocking(False)
    win = Gtk.Window(type=Gtk.WindowType.TOPLEVEL)
    win.set_app_paintable(True)
    win.set_visual(win.get_screen().get_rgba_visual())
    win.set_accept_focus(False)
    win.set_default_size(420, 80)
    GtkLayerShell.init_for_window(win)
    GtkLayerShell.set_namespace(win, "depose-dictation")
    GtkLayerShell.set_layer(win, GtkLayerShell.Layer.OVERLAY)
    GtkLayerShell.set_keyboard_mode(win, GtkLayerShell.KeyboardMode.NONE)
    GtkLayerShell.set_anchor(win, GtkLayerShell.Edge.BOTTOM, True)
    GtkLayerShell.set_margin(win, GtkLayerShell.Edge.BOTTOM, 130)
    win.connect("realize", lambda *_: win.get_window().input_shape_combine_region(cairo.Region(), 0, 0))
    levels = deque([0.] * 13, maxlen=13)
    state, caption = "idle", ""
    timer = hide = 0

    def paint(widget, ctx):
        ctx.set_operator(cairo.OPERATOR_CLEAR)
        ctx.paint()
        ctx.set_operator(cairo.OPERATOR_OVER)
        width, height = widget.get_allocated_width(), widget.get_allocated_height()
        draw(ctx, width, height, state, levels, time.monotonic())
        if caption:
            layout = widget.create_pango_layout(caption)
            layout.set_font_description(Pango.FontDescription.from_string("Sans 10"))
            layout.set_width((width - 24) * Pango.SCALE)
            layout.set_ellipsize(Pango.EllipsizeMode.START)
            layout.set_single_paragraph_mode(True)
            _, bounds = layout.get_pixel_extents()
            x = (width - bounds.width) / 2
            ctx.set_source_rgba(.03, .03, .03, .94)
            capsule(ctx, x - 9, 4, max(bounds.width + 18, 26), 26)
            ctx.fill()
            ctx.set_source_rgb(1, 1, 1)
            ctx.move_to(x, 4 + (26 - bounds.height) / 2)
            PangoCairo.show_layout(ctx, layout)
        return True

    def disappear():
        nonlocal hide
        hide = 0
        win.hide()
        return False

    def animate():
        win.queue_draw()
        return True

    def receive(_, condition):
        nonlocal state, caption, timer, hide
        if condition & (GLib.IO_HUP | GLib.IO_ERR):
            Gtk.main_quit()
            return False
        while True:
            try:
                msg = json.loads(channel.recv(4096))
            except BlockingIOError:
                break
            state = msg["state"]
            caption = msg["text"]
            if state == "recording" and msg["level"] is not None:
                levels.append(min(1., max(0., float(msg["level"]))))
            elif state == "recording":
                levels.clear()
                levels.extend([0.] * 13)
        if hide:
            GLib.source_remove(hide)
            hide = 0
        if timer and state != "processing":
            GLib.source_remove(timer)
            timer = 0
        if state == "processing" and not timer:
            timer = GLib.timeout_add(70, animate)
        if state in ("delivered", "failed"):
            hide = GLib.timeout_add(3500, disappear)
        win.show_all()
        win.queue_draw()
        return True

    win.connect("draw", paint)
    GLib.io_add_watch(channel.fileno(), GLib.IO_IN | GLib.IO_HUP | GLib.IO_ERR, receive)
    Gtk.main()
    channel.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(run(int(sys.argv[1])))
