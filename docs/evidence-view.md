# Evidence for programs

Send an [depose request](request.md) as JSON on standard input. Set
`output.retention` to `evidence` and provide a source and bundle directory.
The request and audio need separate inputs when the request uses stdin.

```sh
depose run --setup evidence --request - --json < request.json
depose evidence view BUNDLE --manifest-sha256 DIGEST
depose evidence verify BUNDLE --json
depose evidence read BUNDLE MEMBER --manifest-sha256 DIGEST
```

The run returns `ai-transcribe-result/1`. Its `bundle` is null until a bundle
can be verified and bound to the result. A bundle reference carries its path,
job ID, bundle ID and logical manifest SHA-256. Pass that digest to inspections
to require the same closure. Compare the view's job and bundle IDs to the
result when consuming both.

## Verification and selected reads

`verify`, `read` and `view` verify the complete evidence closure from logical
bytes, regardless of storage compression. They work locally without credential
lookup, custody resolution or inference. `verify --json` returns the logical
manifest SHA-256, bundle ID, job ID and manifest status. `read` accepts
`manifest.json` or one exact inventoried logical member path. It buffers that
member privately while checking the closure and emits the verified bytes
verbatim, including for binary members. Large members can use temporary disk
space. Callers should use `view` for transcript data and `read` for a member
they need to preserve verbatim. `cat` is an alias for `read`.

Inspection exits 0 for a verified read, including valid evidence of a partial,
empty, failed or cancelled run. The manifest status describes the job. Exit 2
means the arguments or member selection were invalid, exit 1 means the
bundle could not be verified or read, and exit 130 means inspection was
interrupted. A failed closure, including a manifest digest mismatch, emits no
transcript or member bytes.

## The consumer document

`view` emits one `ai-transcribe-view/1` object. Consumers can ignore new
fields. IDs are opaque. Digest and length pairs identify logical bytes.
Member objects contain `path`, `sha256`, `bytes` and `role`. Evidence
references with a `path` identify records available through `read`.

- `bundle`, `status` and `gaps` identify the closure and declared retention
  gaps. Verification establishes integrity of what the manifest inventories.
- `source`, `acquisition` and `retained_audio` describe available source
  identity, acquisition time and selected format, original audio and exact
  supplier-info digest, and retained audio codec and derivation. The source
  metadata can be supplier-asserted. A null `member` means there are no
  matching inventoried bytes for that observation. It can still have a
  recorded digest. A member must match the recorded path, digest and any
  required length in its summary group. With `evidence.retained_audio = true`
  and `custody.retain_source = false`, `retained_audio.member` exposes the
  verified prepared Opus member while derived inputs leave
  `acquisition.media.member` null and omit `acquired-media`. Consumers can check
  the video ID, format, info digest and input audio digest against their own
  acquisition, and require a native or derived Opus member with verified digests
  when appropriate.
- `readings` lists every inventoried transcript projection in manifest order.
  Each has its own ID, member, subject, clock, producer, utterances, review
  flags and coverage. An utterance keeps its source-time seconds, timing
  origin, words, region labels and speaker labels as supplied. Untimed
  intervals stay null. A chunk-only interval describes the inference window.
  Native confidence observations appear on their exact words, with their
  producer and scale. Speaker labels may be chunk-local. The clock gives the
  recorded reference sample clock and rate when available, including the
  combined plan for a reading continued on another route. Derived readings
  can name their contributing record and input readings, and utterances can
  carry per-unit text, timing and language lineage.
- `producer` within a reading distinguishes the selected route and requested
  model from the observed model and supplier. An absent or mixed observation
  yields null at reading level. Where a successful attempt binds a window,
  the corresponding utterance can expose its observations using the window's
  route. A local model name requires a load observation and matching verified
  assets. `model_manifest_digest` identifies the assets separately. A
  provider's qualified or configured model name does not supply a missing
  observation. `recorded_inference` carries the engine and model identity
  asserted by a summary that binds the exact reading, with the summary's
  producer and evidence reference. It can supply missing engine metadata.
  Bundle verification establishes the integrity of this assertion as stored.
- `primary_reading_id` identifies the default projection used by export.
  Top-level `utterances`, `producer` and `coverage` mirror that reading.
  Without a recorded, inventoried default, these are empty, null and null.
  A retained empty projection has its own ID and coverage, with no invented
  utterances. Coverage includes the retained rows even when no text was
  emitted. `covered` and `missing` summarize observed intervals.
- `cost` separates recorded actual, estimated, confirmed and conservative
  amounts in USD. Unknown amounts stay null. Its outcome and attempt
  references identify the recorded basis, including price evidence and any
  generation reconciliation. Job totals come from the recorded job outcome
  or latest reconciliation. Each cloud reading sums estimates and charges
  from its own unique dispatches, including retries. An attempt's
  `dispatch_evidence` identifies the original reservation and `evidence`
  identifies the applicable charge record. Refusals before dispatch carry
  no spend. Incomplete dispatch evidence leaves the corresponding total
  null. An unconfirmed charge, including a failure with a retained
  reservation, leaves actual cost null. A confirmed zero stays zero.
  A local reading uses the amounts recorded for its own inference.
- `syntheses` holds supplied, attributed synthesis records in manifest order.
  `authoritative_synthesis` exposes the latest synthesis marked
  `authoritative: true`, or `null` when none is present. Every source reading
  retains its own ID and provenance.
- `layer_plan` and `layer_observations` list the corresponding retained record
  members when present. Use each member's `path` with `evidence read` and the
  view's `bundle.manifest_sha256` to retrieve the full decision or observations.
  Observations link the reference preparation, contributing readings and
  supplier evidence. Speaker comparisons identify their target reading and
  carry sample intervals or window associations according to available timing.

## External synthesis

```sh
depose evidence synthesize BUNDLE [--source OTHER_BUNDLE ...] --input synthesis.json --bundle-dir NEW_BUNDLE
```

Supply an `ai-transcribe-synthesis/2` document (up to 8 MiB); legacy
`ai-transcribe-synthesis/1` documents remain accepted for single-bundle inputs.

```json
{
  "schema": "ai-transcribe-synthesis/2",
  "producer": "example-harness:example-model#high",
  "authoritative": true,
  "readings": [
    {
      "id": "projection-00000000000000000000000000000001",
      "sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
      "bundle_id": "bundle-00000000000000000000000000000001",
      "manifest_sha256": "1111111111111111111111111111111111111111111111111111111111111111"
    }
  ],
  "text": "The supplied synthesis text.",
  "segments": [
    {"start": 0.0, "end": 4.5, "text": "The supplied synthesis text."}
  ],
  "notes": "Optional reconciliation summary."
}
```

Use each reading's `id` and `member.sha256` from the source view (plus
`bundle_id` and `manifest_sha256` when binding readings across separate source
bundles passed with `--source`). In `ai-transcribe-synthesis/2`, `producer`
must carry a canonical `harness:model#effort` coordinate (with matching optional
`harness`, `model`, and `effort` fields), and `"unknown"` placeholders are
refused. When `--source` is used, every source bundle must verify independently
and share the exact same acquired input audio SHA-256; each extra bundle's
manifest, acquisition record, and referenced reading bytes are copied into the
new bundle so verification remains self-contained offline.

The command verifies every source and reference before writing, copies the
primary source closure, binds its manifest and publishes a new manifest last.
Failures have the inspection exit codes. An interrupted publication can leave
an incomplete destination without a verified manifest. Use a fresh destination
for another contribution. An existing completed bundle is protected from
replacement.

The success receipt names the new `bundle` reference and `record.path`.
Use `view` to get its synthesis text, `authoritative_synthesis`, and reading
references, `read` to copy the exact synthesis record, `evidence export
--synthesis` to render deterministic `.md`/`.vtt`/`.srt`/`.jsonl` exports, or
`evidence custody deposit-transcripts --synthesis --hold DIR` to deposit them
into mediahold custody. To accumulate syntheses, use the previous contribution
bundle as the next source. A synthesis contributes no new ASR projection,
timing, or speaker observations.

## Operations

`evidence export` takes the same projection, format and destination as
`convert`. It verifies the bundle and produces the export and conversion
descriptor. `evidence correct`, `evidence enrich`, `evidence reconcile` and
`evidence custody` take the same arguments and retain the same authority,
result and exit codes as their top-level commands. Enrichment can run
explicit local passes. Reconciliation can make authorized generation metadata
lookups. Custody has explicit `deposit` and `unregister` operations and uses
the existing custody configuration. The top-level commands and the
`provide` interface remain available.
