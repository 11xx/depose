#!/usr/bin/env python3
"""Measure archival codecs over disposable bundle copies, without inference."""
from __future__ import annotations

import argparse
import json
import statistics
import struct
import time
from pathlib import Path

import zstandard as zstd

from ai_transcribe.evidence import read_bytes
from ai_transcribe._archive import MEDIA



def measure(bodies, level, dictionary=None):
    compressor = zstd.ZstdCompressor(level=level, dict_data=dictionary, write_checksum=True)
    decompressor = zstd.ZstdDecompressor(dict_data=dictionary)
    encoded = [compressor.compress(body) for body in bodies]
    compress_times, decompress_times = [], []
    for _ in range(3):
        started = time.perf_counter()
        for body in bodies:
            compressor.compress(body)
        compress_times.append(time.perf_counter() - started)
        started = time.perf_counter()
        for body, compressed in zip(bodies, encoded):
            assert decompressor.decompress(compressed) == body
        decompress_times.append(time.perf_counter() - started)
    total = sum(map(len, bodies))
    stored = sum(map(len, encoded)) + (len(dictionary.as_bytes()) if dictionary else 0)
    return {'logical_bytes': total, 'stored_bytes': stored, 'ratio': round(total / stored, 2),
            'compress_MB_s': round(total / statistics.median(compress_times) / 1e6, 1),
            'decompress_MB_s': round(total / statistics.median(decompress_times) / 1e6, 1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('copies', type=Path, nargs='+', help='Disposable bundle copies')
    args = parser.parse_args()
    for root in args.copies:
        manifest = json.loads(read_bytes(root / 'manifest.json'))
        artifacts = [a for group in ('files', 'records', 'projections') for a in manifest[group]]
        members = [(a['path'], read_bytes(root / a['path'])) for a in artifacts
                   if a['role'] != 'cloud-input' and Path(a['path']).suffix not in MEDIA]
        members.append(('manifest.json', read_bytes(root / 'manifest.json')))
        bodies = [body for _, body in members]
        records = [read_bytes(root / a['path']) for a in manifest['records']]
        training, heldout = records[::2], records[1::2]
        started = time.perf_counter()
        dictionary = zstd.train_dictionary(8192, training)
        training_ms = round((time.perf_counter() - started) * 1000, 1)
        small = [body for body in records if len(body) <= 16384]
        small_training, small_heldout = small[::2], small[1::2]
        started = time.perf_counter()
        small_dictionary = zstd.train_dictionary(8192, small_training)
        small_training_ms = round((time.perf_counter() - started) * 1000, 1)
        packed = b''.join(struct.pack('<I', len(body)) + body for body in records)
        rows, per_file = [], []
        for level in (3, 9, 11, 19):
            per_file.extend({'path': path, 'level': level, **measure([body], level)}
                            for path, body in members)
            for label, data, dictionary_data in [('per-file', bodies, None), ('records-per-file', records, None),
                       ('records-packed', [packed], None), ('records-heldout', heldout, None),
                       ('records-dictionary-heldout', heldout, dictionary),
                       ('small-json-heldout', small_heldout, None),
                       ('small-json-dictionary-heldout', small_heldout, small_dictionary)]:
                rows.append({'mode': label, 'level': level, **measure(data, level, dictionary_data)})
        before = sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
        drop = sum(a['bytes'] for a in artifacts if a['role'] == 'cloud-input')
        print(json.dumps({'bundle': root.name, 'before_bytes': before, 'chunk_audio_bytes': drop,
                         'dictionary_training_ms': training_ms, 'small_dictionary_training_ms': small_training_ms,
                         'small_record_count': len(small), 'measurements': rows, 'per_file': per_file}, indent=2))


if __name__ == '__main__':
    main()
