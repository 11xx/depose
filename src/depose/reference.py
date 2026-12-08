"""The request reference, written from the field table and the built-in setups.

`python -m depose.reference` prints the document that `docs/request.md` holds.
"""
from __future__ import annotations

from . import request, setups

DOCUMENT = """# The request

Every call is one request: every field below with a value. This page is generated from the
field table in `src/depose/request.py` and the built-in setups in
`src/depose/setups.py`; `python -m depose.reference > docs/request.md` rewrites it.

## Where a value comes from

Each layer is laid over the one before it, so the last one that sets a field decides it:

1. the default in the table below;
2. the top level of the settings file;
3. the built-in setup the call names with `--setup NAME`;
4. `[setups.NAME]` in the settings file, which may also define a setup of the user's own;
5. the call: a request document given with `--request FILE|-`, then the flags, then `--set KEY=VALUE`.

The config file holds request keys as TOML. Lookup uses `--config PATH`, then a
nonempty `DEPOSE_CONFIG`, then `config.toml` in the Depose XDG config directory.
An explicitly selected file must be readable. Default discovery refuses a
legacy `settings.toml` in that directory, even when `config.toml` also exists.
Move the legacy configuration to `config.toml` before using default discovery.
Relative `output.dir` and `state.jobs_dir` values written in a TOML config file
resolve against that config file's parent directory rather than the process
working directory. Relative paths supplied through command-line flags (`--output-dir`,
`--jobs-dir`), `--set`, or a JSON `--request` document resolve against the process
working directory. Job-handle evidence commands (`evidence view`, `verify`, `read`,
`correct`, `enrich`, and `custody`) accept `--setup NAME` (defaulting to `cli`, like `run`)
and `--jobs-dir PATH` to select the matching job store without touching the global store.
`usage.jsonl` and `keys.toml` remain in their global XDG directories unless the
XDG environment variables are overridden.
A request document holds its keys as JSON. The setup-only
`[setups.NAME.dictionary]` table authorizes recipients as described in the
[personal dictionary guide](personal-dictionary.md). Set `hints.dictionary = false`
(`--no-dictionary`) to disable personal dictionary rules and upload hints for a
config, setup, or call.
`hints.dictionary_terms` is resolved for storage and dispatch when a new call
names a source. A key outside the request and settings schemas is refused with exit 2.
A layer that sets a common `regions` field replaces what an earlier layer set for one
engine under `regions.ENGINE`.
The [local dictation service](dictation-service.md) reads its spending limits from
`[service]` in settings and its optional worker expiry from `[setups.NAME.service]`.
URL acquisition diagnostics and optional self-updates read `[yt_dlp]` in settings
(`update = "prompt" | "auto" | "never"`, `prompt_timeout_seconds`, and `stale_after_days`,
defaulting to `"prompt"`, `15`, and `30`; `DEPOSE_YT_DLP_UPDATE` overrides `update` and
`DEPOSE_NONINTERACTIVE=1` disables interactive prompts). `[yt_dlp]` is machine-local and
does not affect `request_sha256` or `policy_sha256`.

A bundle keeps the resolved fields as its `request` record, and a job runs the request it was
submitted with. Stored requests may omit the default `output.retention = evidence`, an
unset `output.caller_tag`, an unset `state.jobs_dir`, the default `hints.dictionary = true`,
and the default `evidence.retained_audio = false`.

## Retention

`run --retention none` returns the transcription in text or with `--json`. Media and intermediate
files use private scratch that is removed when the call ends. `receipt` keeps one content-free usage
record per call. `evidence` also keeps the job and bundle and supports exports and source custody.
See the [usage report](../README.md#usage-report) for the stored measurements and report.

Private calls reuse installed asset verification records when the recorded digest and stat
facts still match. They read those records without updating timestamps and keep verification
refreshes, locks and worker caches in private scratch.

The top-level settings for bundle output, request capture and source keeping apply to evidence
runs. An evidence-only output or keeping option set by a named setup or the call conflicts
with `none` and `receipt`. To use those options, select `evidence`.

`plan` shows the effective retention, ZDR policy, route, estimated cost and whether the
known input can use the single-utterance route. It dispatches no transcription or usage
receipt. With regions and optional output layers off, a compatible audio-only clip of up to
30 seconds and within one requested chunk can skip PCM preparation and padding. Short
private input quotes round the observed duration up to a whole millisecond. A whole-file
upload uses that clock for per-attempt admission, with current prices and any spend already
reserved by the call.

## Layers and independent readings

`layers` is a table keyed by `text`, `segments`, `words`, `speakers`, `confidence`,
`events`, `language` or `regions`. Set each entry to `require`, `prefer` or `optional`,
or supply an object with `mode` and an exact supplier `route`. The default mode in an
object is `require`. For regions the supplier name is the registered region provider.
Each run has a primary text reading. A text pin or `routing.model` fixes its producer.
`readings` takes a count of additional distinct producers or a list of exact routes.
For example, `--layer speakers=require --layer confidence=prefer --readings 1`
asks for speakers and two distinct text readings, with confidence preferred where feasible.

The planner admits the smallest affordable set of passes that satisfies the required
layers and named readings, then considers preferred layers and route order. An optional
layer can come from a selected pass. The plan names each supplied or omitted layer,
the binding, any region pass and the combined estimated charge. A required layer
without a qualified supplier refuses the request before transcription. Cloud uploads
and retries use one cumulative ceiling, with price admission again at dispatch.
Estimates include staged chunk padding. Uploads may still be refused after a price
change or after earlier billable attempts consume the remaining ceiling.

Layer decisions and observations are retained in evidence bundles. Each reading has its
own projection and supplier observations. Segments, words and confidence describe that
reading. Speaker labels are local to the supplying pass and chunk. A speaker comparison
uses covered sample intervals on the same prepared audio clock. Untimed or chunk-only
units can carry window associations. Competing claims, incomplete coverage and timing
limited to a window leave the corresponding units unassigned. The comparison
preserves provider labels as claims. It carries no recording-wide speaker identity.
Private runs return the readings and their layer observations in the JSON result.

A prior verified bundle can supply content observations via `source.observations`
and `source.observations_sha256`. Supply the digest of the verified logical manifest
bytes, as reported by `evidence verify --json`. The acquired source bytes must also match.
Fully observed language and singing or music coverage can favor a route with a dated,
matching catalog preference. Missing or conflicting observations leave route order
to the normal preference. The plan records any content observation and preference used.

`routing.also` and the legacy `features` fields remain valid. When using the layer
planner, legacy extra routes add distinct readings to the primary. Repeating the
same route, including the primary, produces one reading for that route. Legacy
feature fields still control transcriber requests. Vocabulary, prompt, text policy
and seed are controls.

## Command output

Bare sources and `run` use the same request and result. `--hold ROOT SUBJECT`
(`source.hold`) transcribes an existing `mediahold` archive subject offline by
resolving it through `mediahold resolve --request - --json`, verifying archive
UUID, managed locator containment, byte length, and streaming SHA-256 before
reading media. It prefers an unambiguous audio-only `media` rendition and falls
back to offline audio extraction from a held playable `derivative` or `media`
video rendition with an unambiguous audio stream. Held bytes are cited by
default without re-depositing or duplicating raw media into the bundle, and
supplier metadata is synthesized from the capture's verified
`mediahold.selection/1` sidecar when present. Human stdout holds
the transcript or, when one was exported, its path. A refusal has no
transcript on stdout. Use `--json` for one result document, with the export
path when available. Human stderr reports status, routing and costs. On a
terminal, each route updates one chunk line in place. Redirected stderr
prints fallback decisions and the final account without cursor controls.
Retained evidence preserves the underlying observations in either mode.

## Setups

{setups}
`depose setup list` names every setup and `depose setup show NAME` prints the
request one resolves to. `run`, `plan` and the bare command use `cli` when no setup is named.
Select `--setup evidence` for evidence consumers. Cloud dispatches under `notes` and `dictation` require
zero data retention, including when an override sets `routing.zdr` to false. Their built-in
cloud order is MAI-Transcribe 2 followed by OpenRouter Scribe v2. The `cli` and `evidence`
cloud order is MAI-Transcribe 2, Grok STT 2.0, then OpenRouter Scribe v2. An explicit preset
or speed sort uses preset routing. Local preference, backend restrictions, exact selectors,
credentials, privacy and price still govern eligibility. Direct ElevenLabs requires an exact
model selector. Both protected setups default
to `receipt`. Set `--retention none` or put `retention = "none"` under
`[setups.dictation.output]` for write-free dictation. Select `evidence` to keep a job and bundle.

`depose setup show [NAME] --json` prints the `ai-transcribe-request/1` request envelope
(adding `file` when `NAME` is omitted). `depose setup policy [NAME] --json` (also
accepting `--setup NAME`, defaulting to `cli` like `run` and `plan`) prints a
source-independent `depose-policy/1` JSON document with `setup`, `policy_sha256`, and the
canonical `policy` object; without `--json` it prints `policy_sha256`. `depose plan --json`
emits the same `policy_sha256` for the same effective request policy. `policy_sha256` is
the SHA-256 digest of the canonical `depose-policy/1` JSON object containing `routing`
(with canonicalized `routing.for`, `routing.setup_order`, `routing.offline`, and without
`routing.fixture_sha256`), `layers`, `readings`, `features`, effective per-engine
`regions`, `audio`, `cloud`, `local`, caller `hints` (`languages`, `keywords`, `prompt`),
and a content-free `dictionary` fingerprint (`enabled: false` when disabled, or
`enabled: true` with `rules_sha256` and `terms_sha256` of applicable rules and upload
terms without exposing raw terms). `source.*`, `output.*`, `state.*`, `evidence.*`,
`custody.*`, and realized route or runtime availability are excluded so `policy_sha256`
is computable before acquisition and independent of source or storage paths. Use `--set`
for retry and pacing overrides.

## Fields

A field that is unset has no value. On a command line a boolean flag also has a `--no-` form, a
flag that takes a list repeats, and `--set KEY=` unsets a field that may be unset; `--set` writes
a list as `KEY=a,b`.

{fields}"""


def document() -> str:
    return DOCUMENT.format(setups=setups.reference(), fields=request.reference()).rstrip() + "\n"


if __name__ == "__main__":
    print(document(), end="")
