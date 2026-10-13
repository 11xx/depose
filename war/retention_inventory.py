#!/usr/bin/env python3
"""Conservative, read-only benchmark bundle inventory; never authorize deletion."""
from __future__ import annotations

import argparse
import json
import os
import stat
from pathlib import Path

from ai_transcribe.domain import EvidenceManifest, Sha256

TEXT_SUFFIXES = {'.json', '.jsonl', '.toml', '.md', '.txt'}
MAX_TEXT_BYTES = 4 * 1024 * 1024
MAX_SCAN_BYTES = 128 * 1024 * 1024


def walk(root):
    for directory, dirs, files in os.walk(root, followlinks=False):
        parent = Path(directory)
        for name in list(dirs):
            path = parent / name
            if path.is_symlink():
                dirs.remove(name)
                yield path
        for name in files:
            yield parent / name


def inventory(root, *, references=()):
    if root.is_symlink() or not root.is_dir():
        raise ValueError('bench root must be a real directory')
    root = root.absolute()
    files = sorted(walk(root))
    metadata, hazards, bundles = [], [], []
    scanned = 0
    for path in files:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode):
            hazards.append({'path': str(path.relative_to(root)), 'reason': 'non-regular-entry-kept'})
            continue
        if path.suffix in TEXT_SUFFIXES:
            if info.st_size > MAX_TEXT_BYTES or scanned + info.st_size > MAX_SCAN_BYTES:
                hazards.append({'path': str(path.relative_to(root)), 'reason': 'metadata-too-large-unscanned'})
            else:
                metadata.append((str(path), path.read_text(errors='replace')))
                scanned += info.st_size
        if path.name == 'manifest.json':
            try:
                manifest = EvidenceManifest.from_bytes(path.read_bytes())
                bundles.append({'path': str(path.parent.relative_to(root)), 'bundle_id': str(manifest.id),
                                'job_id': str(manifest.job_id), 'logical_manifest_sha256': str(Sha256.of(manifest.to_bytes()))})
            except (ValueError, OSError) as exc:
                hazards.append({'path': str(path.relative_to(root)), 'reason': 'unreadable-or-unrecognized-manifest-kept',
                                'detail': str(exc)})
    for location in references:
        if location.is_symlink():
            hazards.append({'path': str(location), 'reason': 'external-reference-link-unscanned'})
            continue
        paths = sorted(walk(location)) if location.is_dir() else [location]
        for path in paths:
            info = path.lstat()
            if stat.S_ISREG(info.st_mode) and path.suffix in TEXT_SUFFIXES and info.st_size <= MAX_TEXT_BYTES and scanned + info.st_size <= MAX_SCAN_BYTES:
                metadata.append((str(path), path.read_text(errors='replace')))
                scanned += info.st_size
    for bundle in bundles:
        directory = root / bundle['path']
        owned = [p for p in files if p.is_relative_to(directory)]
        inodes, allocated, logical = set(), 0, 0
        for path in owned:
            info = path.lstat()
            key = info.st_dev, info.st_ino
            if key not in inodes:
                inodes.add(key)
                allocated += info.st_blocks * 512
                logical += info.st_size
        identities = (bundle['bundle_id'], bundle['logical_manifest_sha256'], str(directory))
        owned_paths = {str(p) for p in owned}
        cited = sorted({source for source, body in metadata if source not in owned_paths
                        and any(identity in body for identity in identities)})
        bundle.update(allocated_bytes=allocated, logical_bytes=logical, reference_sources=cited,
                      proposed='keep', reasons=['reference-present' if cited else 'ownership-or-reference-closure-unproven'])
    return {'schema': 'ai-transcribe-bench-retention-inventory/1', 'root': str(root), 'bundles': bundles,
            'hazards': hazards, 'deletion_authorized': False, 'reference_scan_complete': False,
            'required_followup': 'Close the series, exclude writers, prove all ownership and custody edges, then freeze and recheck a deletion inventory.'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--references', type=Path, action='append', default=[])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    result = inventory(args.root, references=args.references)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
