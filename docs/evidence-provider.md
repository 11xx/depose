# Evidence provider library

`ai_transcribe.domain` defines stdlib dataclasses and string enums. Wire objects
support `to_dict`, `to_bytes`, `from_dict`, and `from_bytes`. JSON uses UTF-8,
finite numbers, unique object keys, and deterministic key order. Readers reject
unknown contract fields and enum values; evidence record `kind` and `data` are
extensible strings and JSON objects, so unfamiliar producer records remain
readable without interpreting their payload.

Opaque identifiers contain a kind and 128 random bits. `OpaqueId.mint` creates
identities; `OpaqueId.parse` reads identities. `Sha256.of` and `Sha256.parse`
identify bytes, never jobs or attempts. Identical bytes can belong to distinct
observations. Producer identities record package, version, source revision and
whether that source was modified; unknown build coordinates are null.

## Schemas

`ai-transcribe-evidence/1` is an `EvidenceManifest` with bundle and job IDs,
producer, status, artifact inventories (`files`, `records`, `projections`),
gaps and fallback observations. Each artifact carries a relative path, byte
length, SHA-256 and role. `EvidenceRecord` carries an ID, extensible kind,
producer, effective options, status, explicit references, opaque data and
fallbacks. Only the explicit `references` fields establish closure edges.

`ai-transcribe-transcript/1` is JSONL: one `TranscriptHeader`, followed by
`Utterance`, `Coverage`, and `ReviewFlag` records. The header identifies the
projection, job, segmentation, plan, producer, options and evidence references.
Utterances preserve text, speaker, words, source-time intervals, timing origins,
region IDs and attributed region labels. Timing origins are `engine`, `aligned`,
`interpolated`, `chunk-only`, or `untimed`; untimed text has null endpoints.
Coverage names `transcribed`, `not-selected`, `transcribed-empty`, `failed`,
`not-attempted`, or `classification-unknown`. A review flag attributes a concern
to a producer and an utterance; it does not remove text.

`ai-transcribe-provider/1` is a `ProviderEnvelope` containing an operation,
optional job ID, mutation receipt, status, handles, counts and typed problems.
Bodies are opt-in through explicit reads of handles. A receipt identifies the
mutation, job, operation key and request digest.

## Status and recovery

Status fields stay independent:

- `processing`: `not-run`, `running`, `succeeded`, `abstained`, `failed`,
  `unavailable`, `cancelled`.
- `result_kind`: `nonempty`, `successful-empty`, `partial`, `none`.
- `reference_integrity`: `intact`, `missing`, `corrupt`, `erased`, `unknown`.
- `context_currency`: `current`, `stale`, `unknown`.

The closed `ErrorCode` vocabulary covers operation-key conflicts, unverifiable
or excessive cost, invalid bundles or requests, exhausted routes, absent engines
or unverified models, missing authority, indeterminate dispatch, publication
conflicts and storage failures. `Problem` carries recovery operations with
arguments. Callers supply the concrete recovery coordinates to `Problem.make`.
`bundle-invalid` always names its failing field and has no retry. An exhausted
route includes the deterministic capabilities that remain. Indeterminate
attempts recover through observation, not automatic dispatch.

Cost estimates record duration, per-minute price, estimated USD, ceiling
(default 0.20 USD) and price evidence. Unknown prices and estimates are null.
Fallback observations retain source route, destination route, reason and cost
estimate; these types do not perform routing or authorize expenditure.

## Speech maps

`SpeechMap` covers its full duration with adjacent, non-overlapping regions.
Each region has a classification (`speech`, `non_speech`, `unclassified`,
`unknown`), a separate selection decision and reason, and a multi-label set.
Each label carries a detector identity and a score in [0, 1]. Speech, music and
singing may coexist; labels do not imply exclusion. A fixed segmenter can leave
labels empty. Projection utterances carry the labels of their source regions.

## Publication and closure

`ai_transcribe.evidence.EvidenceWriter(directory, job_id=..., producer=...)`
accepts bytes, chunk iterators, files, producer records and transcript projections.
Use it as a context manager and call `finish()` to publish the manifest. File
imports and byte imports preserve the supplied bytes, including JSON whitespace.
Chunk iterators support large artifacts without loading them into memory.

The layout is `manifest.json`, `files/sha256-<digest>.<ext>`,
`records/<id>.json`, and `projections/<id>.jsonl`. Extensions are lowercase
alphanumeric names. Files and directories are synchronized to disk. Temporary
files are staged in the bundle's parent, outside the closure; a complete file is
linked into place without replacement. Identical existing bytes can be reused.
Conflicting bytes, symlinks or other member types cause a typed publication
refusal. A bundle with an existing manifest refuses another writer.

An artifact read or publication failure contributes a declared gap and no
partial member. References may name a declared gap, whose absence is explicit.
The manifest reports missing reference integrity when gaps exist. A process
crash can leave complete members without a manifest, or a staging file outside
the bundle. Such an unpublished directory has no valid bundle result; callers
must retain or remove it deliberately. `finish()` checks closure and publishes
the manifest last. A manifest publication failure leaves the bundle unpublished.

`verify_bundle(directory)` uses only the standard library and returns a tuple of
`bundle-invalid` problems, each with the failing field and no retry. It checks
schema and enum values, relative layout, regular files, all byte lengths and
hashes, ID/name agreement, transcript record IDs, job identity, explicit evidence
references, segmentation and plan references, review-flag subjects, price
evidence, declared gaps, and extra members. It rejects symlinks in the root,
ancestors, artifact directories and files without traversing them. Unknown
producer payloads stay opaque; their closure edges belong in `references`.
