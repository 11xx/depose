"""Minimal Wayland packet I/O for isolated native-client tests."""
import array
import socket
import struct


def string(text):
    data = text.encode() + b"\0"
    return struct.pack("=I", len(data)) + data + b"\0" * (-len(data) % 4)


class WaylandWire:
    def __init__(self, channel):
        self.channel = channel
        channel.settimeout(2)
        self.fds = []

    def read(self, size):
        result = bytearray()
        while len(result) < size:
            data, control, _, _ = self.channel.recvmsg(size - len(result), socket.CMSG_SPACE(4))
            assert data, "Wayland client disconnected"
            result.extend(data)
            for level, kind, value in control:
                assert (level, kind) == (socket.SOL_SOCKET, socket.SCM_RIGHTS)
                self.fds.extend(array.array("i", value))
        return bytes(result)

    def event(self, obj, opcode, *words, suffix=b""):
        data = struct.pack(f"={len(words)}I", *words) + suffix
        self.channel.sendall(struct.pack("=II", obj, (len(data) + 8) << 16 | opcode) + data)

    def request(self, obj=None, opcode=None):
        sender, header = struct.unpack("=II", self.read(8))
        actual = (sender, header & 0xFFFF)
        assert obj is None or actual == (obj, opcode)
        return self.read((header >> 16) - 8)

    def payload(self, obj, opcode, count):
        return struct.unpack(f"={count}I", self.request(obj, opcode))
