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
