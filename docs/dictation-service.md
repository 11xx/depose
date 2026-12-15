# Local dictation service

`depose serve` accepts one systemd listening descriptor for a loopback TCP socket. The packaged
user socket listens on `127.0.0.1:18791`. It starts the service on demand and holds the listening
socket when the service exits. The process starts without a model, handles one request at a time,
reuses inference connections within its lifetime, and exits after 30 seconds without a connection
once pending metadata work finishes.
`--idle-seconds` changes that interval. The packaged socket queues up to eight connections.

## User units and bearer

`depose serve --units` prints the directory containing the packaged `depose.socket`
and `depose.service`. Copy both to the user systemd unit directory. The service launches
`~/.local/bin/depose`. For a different installation directory, set `ExecStart` to the
absolute command path in a user unit drop-in. Reload the user manager and enable and start the
socket with `systemctl --user enable --now depose.socket`. The user manager removes
the service's private runtime scratch on exit.

The service reads its bearer from the `dictation-token` systemd credential when
`CREDENTIALS_DIRECTORY` is set. Otherwise it reads
`${XDG_DATA_HOME:-~/.local/share}/depose/dictation-token`. Create a random bearer
of at least 32 ASCII characters in a file readable and writable only by its owner. Use the same
value in hyprwhspr's private credential store. Cloud credentials use the regular
`depose key` commands and remain specific to their provider.

## hyprwhspr request

Select hyprwhspr's REST backend and set `rest_endpoint_url` to
`http://127.0.0.1:18791/v1/audio/transcriptions`. Use the client credential-store entry
that supplies standard bearer authentication and the generic OpenAI multipart shape.
Set `rest_api_provider` to that credential-store identifier. Set
`rest_body` to `{"model":"dictation"}` and leave endpoint fallbacks empty.
Set `whisper_prompt_en` to an empty string for the default dictation routes.
hyprwhspr also sends its built-in English prompt when the language is unknown. A free-text
prompt can leave this route chain with no eligible model. Clear any custom prompt for a
language that uses the same routes.

Set `debug_recordings` to `false` to keep successful recordings out of hyprwhspr’s
own audio cache. The service retains failed deliveries for replay.
Choose a client timeout that covers the configured retry waits. Preserve the previous
hyprwhspr configuration so it can be restored if needed.

The endpoint accepts multipart `file` containing 16-bit PCM WAV, a `model` setup name or
exact route, and optional `language`, `prompt`, `response_format=json`, and
`retention=none|receipt`. Omit `model` for the dictation setup. Supported hints depend on
route qualification. Uploads are limited to 16 MiB and 180 seconds of audio. The request
headers and upload must arrive within five seconds. An oversized or overlong
upload receives HTTP 413 with the applicable limit. A body that times out
after request validation receives HTTP 408 when the connection allows a reply.
Desktop capture and retry use their own local recording path, outside these
HTTP limits. Every request carrying an Origin header is forbidden. A valid local bearer is required before processing the upload.
For a canonical PCM WAV, the service takes the media clock from the validated header
and checks that scratch still contains those bytes. Each route applies its own upload format,
encoding and size rules.

A successful response is JSON with a `text` string. Dictation and notes use ZDR-only
cloud routes in order, MAI-Transcribe 2 and OpenRouter Scribe v2. An explicit cloud model
also requires ZDR qualification. Automatic dictation has no local fallback. A named setup inherits top-level routing and retention settings. An explicit local model or
local-only backend keeps its audio on the machine. On a verified faster-whisper CPU or CUDA setup,
`[setups.NAME.service]` can set `warm_seconds` to an idle expiry of up to 3600 seconds.
Its default is zero. A warm worker starts with a request, expires after its own idle
interval, and exits when the service exits. Write-free requests use a fresh worker. The desktop model commands control the native recorder's own worker.

## Recovery and accounting

Each upload checks the current catalog and spend ceiling. When the packaged rows still
match the plan, the service can reuse the catalog bytes it already encoded for that call.

The default retains a single content-free usage receipt through the usual usage ledger.
The HTTP reply carries the corrected text as soon as its reading is ready. Independent
OpenRouter generation lookups run on a separate connection and update that same receipt's
cost, model and provider time when verified. Native timings can arrive with an ordinary
text response. When confirming them would preserve the same words and segment boundaries,
the lookup can finish after delivery. When timing determines which words belong to an
overlapping chunk, or the caller requires a timed reading, the service resolves it before replying.
The service uses one metadata worker with up to four queued receipts. Work expires after
30 seconds. An idle service keeps accepting requests while the worker finishes. A graceful
stop gives the worker up to four seconds to drain. If a lookup fails, expires, or loses its
queue slot, the receipt retains its known measurements and the daily reservation. Verified
measurements are stored atomically under `$XDG_STATE_HOME/depose/dictation-metadata`.
Usage reports read a snapshot of the ledger so a new dictation can append its receipt
while an older report is reading those measurements.
The queued work contains attempt identifiers and accounting fields only.

The service stages each complete accepted WAV and its replay options privately under
`$XDG_STATE_HOME/depose/dictation-recovery` (default `~/.local/state`), removing it
after it writes a successful HTTP response. A failure response after intake includes its
`recovery_id`. After a disconnect or restart, `depose replay` lists the identifiers.
`depose replay ID` uses the original WAV and request options with current settings.
It prints text and removes that recording on success. A replay that could duplicate
earlier exposure requires `--accept-possible-charge`. Each attempt is subject to the
same admission rules. TCP delivery is observed through the response write. Recovery
has no callback from the client's paste step.

Explicit `retention=none`, or a setup's `output.retention = "none"`, leaves no receipt,
daily reservation or recovery recording on success or failure. When `[service] daily_usd`
is configured, paid cloud work is refused in write-free mode because the service cannot
persist its daily exposure; a verified explicit local route remains usable.

Optional dictation spend limits live in the token-free `[service]` settings table and are
unset by default:

```toml
[service]
request_usd = 0.02
daily_usd = 0.20
```

Dictation limits are independent of top-level `[cloud] max_cost_usd` and of CLI or evidence
runs. The per-request cap combines `[service] request_usd` with any setup-specific
`[setups.NAME.cloud] max_cost_usd` when either is set. The service reads its limits at
startup. Before every cloud POST it checks the current catalog price and, outside write-free
mode, atomically reserves the conservative quote against the local calendar day's dictation
exposure. State is shared across dictation service processes, desktop dictation, and replay,
and survives a restart. A verified connection refusal releases its reservation. A submitted
POST counts its quote until the day ends, or a greater reported USD charge when known. This
includes retries and fallbacks. A catalog quote bounds admission when a cap is configured.
Provider billing can still exceed a quote. Unknown billing stays reserved. Ambiguous
failures do not trigger another automatic upload. The usage report distinguishes client wall
time from observed provider time and leaves the actual USD amount absent when it is
unavailable.

The daily counter tracks dictation surfaces (`serve`, `replay`, and desktop `dictation`)
only; CLI and evidence runs recorded in `usage.jsonl` do not count toward `[service] daily_usd`.
Unreadable or unverifiable dictation exposure accounting prevents a new paid service request.
