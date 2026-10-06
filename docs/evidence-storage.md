# Retained evidence storage

Everyday outputs live beneath `--output-dir` (default:
`$XDG_DATA_HOME/ai-transcribe/transcripts`, falling back to
`~/.local/share/ai-transcribe/transcripts`). Each source directory holds readable
exports and `runs/run-<id>/evidence/`. Provider calls use their explicit
`--bundle-dir`. An evidence directory contains:

- `manifest.json`: bundle identity, status and logical artifact inventory.
- `records/<id>.json`: plans, clocks, encoding parameters, requests and outcomes.
- `projections/<id>.jsonl`: attributed transcript records.
- `files/sha256-<digest>.<ext>`: retained media, HTTP response bodies, request recipes and detector artifacts.

SHA-256 names, manifest lengths and references describe logical bytes. After
manifest publication and closure verification, text and detector artifacts use
independent, checksummed zstd level-11 frames when storage saves at least 5%.
Compressed members retain their logical filenames. Their storage prefix is a
zstd skippable frame containing `ai-transcribe-zstd/1`, followed by one zstd
frame; ordinary unmarked bytes remain literal. Files with these exact extensions
stay literal: `.aac`, `.aiff`, `.alac`, `.caf`, `.flac`, `.m4a`, `.mka`, `.mkv`,
`.mov`, `.mp3`, `.mp4`, `.oga`, `.ogg`, `.opus`, `.wav`, `.webm`. Other extensions,
including detector `.track` files, are eligible for compression.
Each replacement is staged outside the closure, synchronized, atomically
renamed and followed by directory synchronization. An interruption leaves a
valid mixture of literal and compressed members; compression can be retried.
Compression errors after publication leave verified jobs successful. A warning
records the failure, and a writable parent receives `<bundle-name>.compression.json`
beside the bundle. The diagnostic identifies the logical manifest and describes
that compression attempt; it is outside bundle closure. A successful
`compress_bundle` retry removes the diagnostic after verifying the compressed
closure. Invalid logical bytes still fail verification. Manifest reads accept at
most 64 MiB of logical bytes, including frames whose decompressed length is
omitted from their header.

Browse either representation without inference or credentials:

```sh
ai-transcribe evidence cat /srv/media/job/evidence manifest.json
ai-transcribe evidence cat /srv/media/job/evidence records/plan-<id>.json
ai-transcribe evidence verify /srv/media/job/evidence
```

`cat` writes logical bytes to stdout after bundle verification and accepts only
an inventoried member or `manifest.json`. For a compressed member, the standard
`zstd -dc /srv/media/job/evidence/manifest.json` also emits logical bytes.
Python callers use `ai_transcribe.evidence.read_bytes(path)`.
Conversion, enrichment, reconciliation and benchmark consumers use this read
path; literal historical bundles require no migration. Versions without the zstd
storage reader treat compressed bundles as corrupt. Versions without store-version
2 support refuse a compacted store. Use a compatible version for either format.

Upload audio is temporary job data. Transport adaptations retain its digest,
length, sample interval, codec parameters and encoder identity. The preparation
record describes decoding prepared media and its reference PCM digest and
clock. Media is retained only by explicit source or PCM retention policy. Byte reproduction requires the same encoder version and bitexact flags.
HTTP responses retain their logical bytes. Requests retain audio-free skeletons,
wire templates, payload digests and transport-plan recipes. Reconstruction resolves the source when needed and checks
the reference PCM, upload audio and final payload digests. Retained or locally
resolved sources require no network access.
Historical full request bodies are byte-preserving reconstruction sources. Historical bundles with separate upload audio remain valid.

The binding is `zstandard==0.25.0`, locked in `uv.lock`, under BSD-3-Clause.
It supports Python 3.12 independently of standard-library zstd availability.

## Source custody

A bundle's closure contains evidence records and optional retained media.
Cited source media is outside closure: verification, conversion, evidence `cat`
and re-projection from retained hypotheses do not acquire audio. Later alignment,
language passes and request-payload regeneration use a common source resolver.
The acquisition record binds SHA-256, size, container, streams, local path or
URL, extractor format, info JSON digest and `custody_subject`. Preparation binds
prepared-media bytes, reference PCM bytes, sample count, sample rate and clock.
`--keep-source` (Python `retain_source=True`) retains acquired and prepared media;
`--keep-temp-media` also keeps PCM. `--no-keep-source` overrides a configured
retention default. The job request and bundle records freeze retention.

Resolution uses a verified bundle copy first, then a caller-supplied path,
configured custodian, recorded local path and finally re-acquisition from the
recorded URL with the exact format ID. Every candidate requires the recorded
SHA-256 and size. Failed candidates allow the next location to be tried; if none
match, the refusal includes the recorded identity and attempted locations and
observations. A changed URL rendition cannot replace the recorded source.
Prepared Opus reproduction checks its own digest before decoding; PCM digest,
sample count and clock must match before any later pass. Tool-version changes
can prevent byte reproduction and cause a refusal.

```sh
ai-transcribe /srv/media/recording.webm --keep-source
ai-transcribe enrich JOB_ID --align --language en --source-path /srv/media/recording.webm
```

Python `reconstruct_request` and `reconstruct_snapshot` accept `source_path` and
an optional `custody` configuration dictionary; otherwise they use operator
settings. Both retained historical bundles and cited bundles use these readers.

Optional settings in `$XDG_CONFIG_HOME/ai-transcribe/settings.toml`:

```toml
[custody]
retain_source = false
custodian = "mediahold"
root = "/srv/media/archive"
archive_id = "00000000-0000-0000-0000-000000000001"
```

Omit `custodian`, `root` and `archive_id` together to disable custodian lookup.
Ai-transcribe requires no mediahold installation when it is unconfigured. A
configured lookup calls `mediahold resolve --root ROOT --request - --json`, with
`mediahold.request/1`, the expected archive UUID, caller `ai-transcribe`, the
recorded subject, null profile and `media` requirement. It accepts
`mediahold.result/1` containing `mediahold.resolve/1` captures and hashes matching
managed or external holdings itself. Resolve does not establish availability.
An absent executable or unavailable holding allows local/URL fallback.

### Explicit mediahold deposit

Ai-transcribe never deposits automatically. An operator keeps a source by
saving its acquired bytes (for URL input, `--keep-source` preserves them) and
submitting a `mediahold deposit` request. Use the acquisition's `custody_subject`
unchanged, its observed digest/size/container/streams, and the acquired media
path. Prepared Opus is a derivative and does not stand in for acquired bytes.
Use a fresh operation key, the archive's actual UUID, the recorded acquisition
time with its authority, and the actual producer/downloader identities.

An illustrative request, with a placeholder digest, is:

```json
{
  "schema": "mediahold.request/1",
  "expected_archive_id": "00000000-0000-0000-0000-000000000001",
  "caller_id": "ai-transcribe",
  "operation_key": "deposit-example-source",
  "subjects": [{"platform": "ai-transcribe", "kind": "sources", "native_id": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}],
  "profile": null,
  "requirements": ["media"],
  "bounds": {},
  "deposit": [{
    "subject": {"platform": "ai-transcribe", "kind": "sources", "native_id": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},
    "canonical_url": "https://www.example.com/watch/example",
    "captured_at": "2026-01-01T00:00:00Z",
    "time_authority": "fetched",
    "producer": {"name": "example-downloader", "version": "1"},
    "artifacts": [{"artifact_id": "source", "source_path": "/srv/media/source.webm", "child_id": null,
      "role": "media", "format_id": "example-format", "container": "matroska,webm", "streams": [],
      "size": 15, "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}]
  }]
}
```

```sh
mediahold deposit --root /srv/media/archive --request /srv/media/deposit.json --json
mediahold verify --root /srv/media/archive --request /srv/media/deposit.json --json
```

Source paths must be absolute regular files without symlink traversal. Deposit
copies declared bytes and checks their size and digest. Keep the original until
fresh verification establishes custody availability. Mediahold's deposit and
resolve interfaces express this workflow without an ai-transcribe dependency.

## Codec measurements

`uv run python war/retention_measure.py COPY_A COPY_B` reads disposable bundle
copies and emits aggregate and individual per-file measurements. It compares
record packing and trains 8 KiB dictionaries on alternating records before
measuring the held-out records, including a separate subset of JSON records
at most 16 KiB. Tables report decimal MB and median in-memory throughput from
three repetitions; filesystem I/O, fsync and dictionary training are excluded
from throughput. Packed records include four-byte length delimiters but exclude
the path index a production archive would require. Dictionary sizes include the
dictionary itself. These measurements represent a 50-minute podcast and a
4.5-minute job.

| Job | Level | Logical MB | Stored MB | Ratio | Compress MB/s | Decompress MB/s |
|---|---:|---:|---:|---:|---:|---:|
| Podcast | 3 | 31.468 | 18.400 | 1.71 | 490.2 | 1132.0 |
| Podcast | 9 | 31.468 | 18.108 | 1.74 | 89.2 | 735.0 |
| Podcast | 19 | 31.468 | 17.916 | 1.76 | 7.1 | 1055.7 |
| Short | 3 | 2.288 | 1.660 | 1.38 | 781.0 | 1080.0 |
| Short | 9 | 2.288 | 1.658 | 1.38 | 302.2 | 1078.9 |
| Short | 19 | 2.288 | 1.656 | 1.38 | 14.4 | 971.5 |

The podcast's retained text (approximately 14 MB), compressed per member:

| Level | Stored MB | Compression seconds per bundle |
|---:|---:|---:|
| 3 | 6.28 | 0.38 |
| 9 | 6.00 | 0.50 |
| 11 | 5.99 | 0.64 |
| 19 | 5.84 | 3.67 |

Decompression speed is independent of the compression level. Level 11 balances
long-term storage and the one-time compression cost. Level-3 frames use the
same storage marker and remain readable without migration or recompression.

Record comparisons:

| Job | Mode | Level | Stored MB | Ratio | Compress MB/s | Decompress MB/s |
|---|---|---:|---:|---:|---:|---:|
| Podcast | Independent records | 3 | 1.935 | 1.57 | 624.0 | 1065.1 |
| Podcast | Independent records | 9 | 1.921 | 1.58 | 139.3 | 953.9 |
| Podcast | Independent records | 19 | 1.911 | 1.59 | 9.5 | 976.8 |
| Podcast | Packed records | 3 | 1.781 | 1.71 | 1031.8 | 1328.2 |
| Podcast | Packed records | 9 | 1.771 | 1.72 | 224.2 | 1246.6 |
| Podcast | Packed records | 19 | 1.766 | 1.72 | 11.9 | 1124.9 |
| Podcast | Held-out independent | 3 | 0.159 | 2.77 | 445.9 | 1096.5 |
| Podcast | Held-out independent | 9 | 0.157 | 2.82 | 95.2 | 1083.9 |
| Podcast | Held-out independent | 19 | 0.153 | 2.88 | 4.7 | 937.8 |
| Podcast | Held-out dictionary | 3 | 0.129 | 3.41 | 491.0 | 1591.2 |
| Podcast | Held-out dictionary | 9 | 0.126 | 3.49 | 55.6 | 1481.7 |
| Podcast | Held-out dictionary | 19 | 0.124 | 3.56 | 8.3 | 1325.4 |
| Podcast | Small JSON held-out | 3 | 0.057 | 2.32 | 240.4 | 601.4 |
| Podcast | Small JSON held-out | 9 | 0.056 | 2.37 | 68.3 | 622.8 |
| Podcast | Small JSON held-out | 19 | 0.055 | 2.41 | 7.6 | 534.5 |
| Podcast | Small JSON dictionary | 3 | 0.047 | 2.85 | 348.9 | 989.0 |
| Podcast | Small JSON dictionary | 9 | 0.044 | 3.01 | 67.0 | 628.6 |
| Podcast | Small JSON dictionary | 19 | 0.044 | 3.04 | 10.6 | 655.6 |
| Short | Independent records | 3 | 0.028 | 2.63 | 263.3 | 685.4 |
| Short | Independent records | 9 | 0.027 | 2.71 | 72.7 | 767.7 |
| Short | Independent records | 19 | 0.027 | 2.74 | 4.8 | 572.2 |
| Short | Packed records | 3 | 0.009 | 8.36 | 899.2 | 2570.1 |
| Short | Packed records | 9 | 0.008 | 8.82 | 194.8 | 2400.8 |
| Short | Packed records | 19 | 0.008 | 9.26 | 2.9 | 1162.9 |
| Short | Held-out independent | 3 | 0.011 | 2.13 | 218.2 | 536.6 |
| Short | Held-out independent | 9 | 0.010 | 2.18 | 75.2 | 624.2 |
| Short | Held-out independent | 19 | 0.010 | 2.19 | 8.1 | 453.9 |
| Short | Held-out dictionary | 3 | 0.015 | 1.49 | 327.7 | 850.8 |
| Short | Held-out dictionary | 9 | 0.015 | 1.52 | 69.2 | 609.8 |
| Short | Held-out dictionary | 19 | 0.015 | 1.53 | 7.9 | 692.9 |
| Short | Small JSON held-out | 3 | 0.011 | 2.13 | 220.9 | 530.4 |
| Short | Small JSON held-out | 9 | 0.010 | 2.18 | 74.9 | 615.7 |
| Short | Small JSON held-out | 19 | 0.010 | 2.19 | 7.8 | 428.2 |
| Short | Small JSON dictionary | 3 | 0.015 | 1.49 | 338.6 | 872.1 |
| Short | Small JSON dictionary | 9 | 0.015 | 1.52 | 72.0 | 784.0 |
| Short | Small JSON dictionary | 19 | 0.015 | 1.53 | 7.8 | 640.6 |

Dictionary training took 78.5 ms for the podcast and
10.7 ms for the short job. The small-record subsets contain
118 and 27 records; their dictionary training took
14.3 and 4.6 ms.

Packing saves about 0.154/0.019 MB
of records at level 3. Dictionaries improve the podcast holdout slightly,
while their storage overhead outweighs savings for the short job. Independent
frames keep member access and crash recovery simple without an index or a
dictionary dependency.

Whole-bundle storage, measured on disposable copies with upload-audio inventory
and references removed and closure verification passing before and after
compression:

| Job | Original bytes | Without separate upload audio | Compressed bytes | Reduction |
|---|---:|---:|---:|---:|
| Podcast | 87,217,671 | 75,259,529 | 62,238,853 | 28.6% |
| Short | 17,754,152 | 15,511,484 | 14,890,020 | 16.1% |

The copies retain historical encoder metadata and exact HTTP payloads. Record
serialization and reference pruning account for the small difference between
removed file bytes (11,913,041 / 2,235,698) and the intermediate size reduction.
The compressor stored 239 podcast members and 48 short-job members as frames.


## Job-store compaction

Runtime state lives under `$XDG_STATE_HOME/ai-transcribe/jobs/jobs.sqlite3`,
falling back to `~/.local/state/ai-transcribe/jobs/jobs.sqlite3`. Cloud snapshots
contain payload digests, sizes and bundle recipe references. Opening the store,
reading job status, resuming work and reconciling costs do not compact rows or
redispatch indeterminate attempts.

Explicit maintenance removes embedded `payload_base64` from historical rows:

```sh
ai-transcribe jobs compact --json
ai-transcribe jobs compact --store-dir /srv/media/job-state --json
ai-transcribe jobs compact --store-dir /srv/media/job-state --vacuum --json
```

The command opens an existing store and refuses missing paths or uninitialized
databases without creating directories, files or metadata. It validates original
attempt and payload digests before making a transactional update. A row-level
error names the offending attempt ID and rolls back all row updates. It preserves job submissions, receipts, outcomes,
attempt IDs, ordering, parent relationships, grants and `request_sha256`.
That digest identifies the originally authorized request. A compacted record's
`request_storage_sha256` validates its audio-free representation separately.
Compacted legacy snapshots carry a wire skeleton and a transport-plan recipe;
dispatch snapshots reference the bundle's request recipe. Store version 2 accepts
compacted records; version 1 stores are readable without compaction.

The report distinguishes record bytes reclaimed, free SQLite page bytes and
physical database bytes reclaimed. Without `--vacuum`, free pages are reusable
inside the database and its file size usually stays constant. `--vacuum` returns
that space to the filesystem. It is a separate SQLite operation after the
compaction transaction; a failed vacuum leaves compacted records valid and can
be retried with the same command.

`ai_transcribe.request_payload.reconstruct_snapshot(bundle, snapshot)` reads a
verified historical full body when available or regenerates from the source
and recipe, checking the payload digest. Ogg recipes preserve the stream serial
and restore page checksums for historical encodings with random serials.
Missing source evidence or a digest mismatch refuses reconstruction; it does
not authorize dispatch.

## Request-payload retention measurements

A 50-minute historical podcast contains 50 full-body request artifacts totaling
15,896,112 logical bytes. A disposable copy with standalone chunk audio omitted
and archival compression enabled occupies 62,238,853 bytes. Replacing those
bodies with request recipes and updating contained references produces a
verified 50,329,816-byte bundle: 11,909,037 fewer bytes (19.1%). A historical
322,408-byte request regenerated from its retained source and recipe matches
its original payload digest, including its recorded Ogg serial. Against the
87,217,671-byte verbatim archive, the combined policy saves 42.3%.

A consistent SQLite backup contains 29 jobs and 276 attempts. Explicit
compaction transforms 247 embedded-payload snapshots. All job rows, attempt
identities, ordering, grants, original request digests and outcomes compare
unchanged; every job remains readable and SQLite integrity checks pass.

| Store measurement | Bytes |
|---|---:|
| Database before compaction | 103,559,168 |
| Attempt-record bytes reclaimed | 102,055,290 |
| Database after compaction without vacuum | 103,559,168 |
| Free pages available for reuse | 102,309,888 |
| Database after vacuum | 1,232,896 |
| Filesystem bytes reclaimed by vacuum | 102,326,272 |

These measurements use copies. Existing full-body bundles require no migration,
and runtime-store compaction occurs only through explicit maintenance.


## Cited-source bundle measurements

Historical archives include separate upload audio and full-body HTTP requests.
The archival representations below omit chunk audio and replace upload request
bodies with digest-checked recipes. The cited-source representations also omit
acquired and prepared media, preserving their identities, provenance and clocks.
Measurements use disposable copies; every representation passes logical closure
verification, without inference or provider requests.

| Job | Original bytes | Retained source, level 3 | Cited source, level 3 | Cited source, level 11 | Reduction from original |
|---|---:|---:|---:|---:|---:|
| 50-minute podcast | 87,217,671 | 50,329,798 | 6,492,929 | 6,191,574 | 92.9% |
| 19-minute talk | 35,964,664 | 21,321,809 | 2,530,152 | 2,467,379 | 93.1% |

The source-media members occupy 43,836,509 and 18,791,294 bytes respectively.
Record serialization, reference pruning and compression account for the
remaining size differences. Source citation plus level 11 saves 87.7% and
88.4% against the retained-source level-3 archives. The disposable copies are
removed after measurement; the original bundles remain untouched.
