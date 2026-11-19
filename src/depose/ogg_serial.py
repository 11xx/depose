"""Restore the recorded Ogg stream serial without changing encoded packets."""
from __future__ import annotations


def _crc_entry(value):
    value <<= 24
    for _ in range(8):
        value = ((value << 1) ^ (0x04C11DB7 if value & 0x80000000 else 0)) & 0xFFFFFFFF
    return value


_CRC = tuple(_crc_entry(value) for value in range(256))


def serial(data):
    return int.from_bytes(data[14:18], "little") if len(data) >= 27 and data[:5] == b"OggS\0" else None


def restore(data, value):
    if serial(data) == value:
        return data
    result, position = bytearray(), 0
    while position < len(data):
        if data[position:position + 5] != b"OggS\0" or len(data) - position < 27:
            raise ValueError("Invalid regenerated Ogg page")
        header_end = position + 27 + data[position + 26]
        end = header_end + sum(data[position + 27:header_end])
        if header_end > len(data) or end > len(data):
            raise ValueError("Truncated regenerated Ogg page")
        page = bytearray(data[position:end])
        page[14:18] = value.to_bytes(4, "little")
        page[22:26] = b"\0" * 4
        crc = 0
        for byte in page:
            crc = ((crc << 8) & 0xFFFFFFFF) ^ _CRC[(crc >> 24) ^ byte]
        page[22:26] = crc.to_bytes(4, "little")
        result.extend(page)
        position = end
    return bytes(result)
