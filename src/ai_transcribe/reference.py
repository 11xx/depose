"""The request reference, written from the field table and the built-in setups.

`python -m ai_transcribe.reference` prints the document that `docs/request.md` holds.
"""
from __future__ import annotations

from . import request, setups

DOCUMENT = """# The request

Every call is one request: every field below with a value. This page is generated from the
field table in `src/ai_transcribe/request.py` and the built-in setups in
`src/ai_transcribe/setups.py`; `python -m ai_transcribe.reference > docs/request.md` rewrites it.

## Where a value comes from

Each layer is laid over the one before it, so the last one that sets a field decides it:

1. the default in the table below;
2. the top level of the settings file;
3. the built-in setup the call names with `--setup NAME`;
4. `[setups.NAME]` in the settings file, which may also define a setup of the user's own;
5. the call: a request document given with `--request FILE|-`, then the flags, then `--set KEY=VALUE`.

The settings file and a request document hold the same tables of keys, the first as TOML and the
second as JSON. A key that is not in the table is refused by name with exit 2, wherever it is
written. A layer that sets a common `regions` field replaces what an earlier layer set for one
engine under `regions.ENGINE`.

A bundle keeps the resolved fields as its `request` record, and a job runs the request it was
submitted with. Stored requests may omit the default `output.retention = evidence` and an
unset `output.caller_tag`.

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

## Setups

{setups}
`ai-transcribe setup list` names every setup and `ai-transcribe setup show NAME` prints the
request one resolves to. `run`, `plan` and the bare command use `cli` when no setup is named;
`provide` uses `evidence`. Cloud dispatches under `notes` and `dictation` require
zero data retention, including when an override sets `routing.zdr` to false. Both setups default
to `receipt`. Set `--retention none` or put `retention = "none"` under
`[setups.dictation.output]` for write-free dictation. Select `evidence` to keep a job and bundle.

`ai-transcribe settings --json` prints the settings file path and the request resolved from its
top-level values with any inspection overrides. Its envelope carries these as `data.file` and
`data.request`. Use `--set` for retry and pacing overrides.

## Fields

A field that is unset has no value. On a command line a boolean flag also has a `--no-` form, a
flag that takes a list repeats, and `--set KEY=` unsets a field that may be unset; `--set` writes
a list as `KEY=a,b`.

{fields}"""


def document() -> str:
    return DOCUMENT.format(setups=setups.reference(), fields=request.reference()).rstrip() + "\n"


if __name__ == "__main__":
    print(document(), end="")
