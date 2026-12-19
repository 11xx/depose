# Depose Dictation

Hold a key to record, then release it to transcribe and paste in the originating Hyprland window. A compact, bottom-centered pill shows the microphone level, processing and delivery status. Successful feedback can show the last eight words for 3.5 seconds. The resident recorder requests visual feedback as soon as it receives a key press. The microphone opens for that take. A supported local model starts loading while you speak. Key release stops capture immediately. The next take can start while the preceding file finishes syncing. The sidecar records only between start and stop. Transcription can continue while the next recording is underway.

The recorder needs PipeWire-Pulse or PulseAudio, `parec`, FFmpeg with libopus, and FFprobe. When built with `libpulse`, an optional `depose-intake-audio` helper keeps an idle audio context with zero open microphone streams between takes for fast source availability checks and low-latency capture, falling back to `pactl` and `parec` when absent. A lightweight `depose-pdeath-exec` helper attaches the Linux parent-death signal before launching capture workers. Desktop delivery queries and dispatches through Hyprland's user Unix IPC socket (falling back to `hyprctl` with Lua dispatcher support) and uses a native client for the Wayland ext or wlr data-control protocol on a single seat. A packaged owner can be installed alongside the Python module. Otherwise Depose builds the owner once in its private cache using a C compiler and the Wayland client headers. Pass the compositor's `WAYLAND_DISPLAY` and `HYPRLAND_INSTANCE_SIGNATURE` to the user systemd manager. On Arch, the recording and delivery dependencies include `libpulse`, `ffmpeg` and `wayland`.

The optional click-through indicator uses Wayland layer shell and Umber's Vulkan renderer on Linux 5.3 or later. The compositor paces animations on the output that displays the pill. The indicator follows fractional or preferred buffer scale when available and otherwise uses the largest integer scale of the outputs it occupies. By default, the helper keeps its Wayland connection, Vulkan device, and pre-warmed pipelines resident across hidden intervals while tearing down the Wayland surface and window swapchain on hide so each press presents immediately. Set `DEPOSE_INDICATOR_RELEASE_ON_HIDE=1` in the daemon environment to release the renderer process on every hide for minimal idle memory instead. The renderer keeps a pipeline cache under `$XDG_CACHE_HOME/depose/umber` (default `~/.cache/depose/umber`). Captions use up to twelve faces from the system sans-serif fallback list supplied by `fc-match`. A readable font file named by `DEPOSE_INDICATOR_FONT` takes the first slot. If the intake process exits during font discovery, the helper cancels and reaps the lookup before exiting.

## Customize the indicator

`depose dictation indicator` opens the native Wayland customizer. Choose an appearance, edit either palette, and preview each dictation phase on a light or dark backdrop. **Test on Overlay** shows that sample on the desktop for about 2.5 seconds. Dictation takes precedence over the sample. **Save** applies your preferences to the running daemon. **Cancel** or Escape closes the window.

```sh
depose dictation indicator show --json
depose dictation indicator preview delivered --text "Example transcript"
depose dictation indicator build
```

The preferences live in `indicator.toml` beside the selected `config.toml` (normally `~/.config/depose/indicator.toml`). Both `--config` and `DEPOSE_CONFIG` select that directory. The daemon watches for edits and atomic replacements, and retains the last valid preferences when an edit fails validation. With system appearance, it follows the XDG Desktop Portal's light or dark preference and defaults to dark when the portal supplies none. The daemon keeps the desktop preference in memory.

```toml
appearance = "system"
preset = "frost"
bottom_margin = 104
shadow_blur = 14.0
shadow_opacity = 0.40
reduced_motion = false
live_transcript = false
live_transcript_lines = 2

[light]
surface = "#f6f7f9"
surface_alpha = 0.94
```

Appearance accepts `system`, `dark` and `light`. Presets are `default`, `frost`, `amber`, `emerald`, `rose` and `high-contrast`. Optional `[dark]` and `[light]` tables override the preset's `surface`, `caption_surface`, `text`, `glyph`, `rim_idle`, `rim_processing`, `rim_delivered`, `rim_failed`, `delivered_glyph` and `failed_glyph` as `#RRGGBB` colors. The surface and caption alpha values span 0.2–1, and `sheen_alpha` spans 0–0.5. The bottom margin accepts 0–400 logical pixels (0–300 on the customizer slider); shadow blur accepts 0–18 pixels and shadow opacity accepts 0–0.85. `live_transcript` defaults to `false`, and `live_transcript_lines` accepts `2` (default) or `3` for the rolling live caption above the waveform pill. Reduced motion removes transitions, caption rolls and looping phase animations.

The `build [DIR]` command builds both native programs into `DIR`, which defaults to `~/.local/bin`. Depose looks beside its launcher, then on PATH, and builds the customizer in its private cache if needed. Editable installs and wheels carry the sources. Builds use a C11 compiler, `pkg-config`, `wayland-scanner`, the Wayland protocols, Vulkan headers, and development files for Wayland, json-c and Umber. For a GLib-free binary, supply HarfBuzz built with GLib disabled. Set `PKG_CONFIG_PATH` for dependencies installed outside the system and user prefixes. The overlay needs a Vulkan 1.3 driver that supports transparent Wayland surfaces, such as Mesa's software Vulkan driver. The daemon's optional portal watcher uses the system's `libsystemd.so.0` and a user session bus.

## Set up push-to-talk

From the checkout, run:

```sh
make install-dictation
depose dictation status
```

The target installs the CLI, builds the indicator, customizer, dictionary window and native capture/edge helpers (`depose-intake-pill`, `depose-indicator-customize`, `depose-dictionary-helper`, `depose-dictation-edge`, `depose-pdeath-exec`, and `depose-intake-audio`) beside the launcher, prepares the clipboard owner and enables both `depose-intake.socket` and `depose-intake.service` for the current user. The dictionary window requires the development packages for Umber Shell including its host, Umber, Gishur, SDL3, Fontconfig, Wayland client and json-c. Run the target again after updating the checkout. In a Hyprland session it warms an idle recorder immediately. Outside a graphical session it enables the units for login. The control socket accepts only the same user's commands. Bare `make install` installs the evidence CLI.

The compositor session must export `WAYLAND_DISPLAY` and `HYPRLAND_INSTANCE_SIGNATURE` to the user systemd manager **before** starting its graphical session target. A launcher that starts the target before launching Hyprland gives the recorder an incomplete environment. For a shell-managed session, import the two variables from Hyprland's startup hook and start the session target after the import succeeds. If the daemon is already running with the old environment, rerun `make install-dictation` from the graphical session while the recorder is idle.

The packaged units are listed by `depose dictation units`. The installer writes its copies under the XDG data directory. User units and drop-ins in the XDG configuration directory take precedence.

Bind push-to-talk keys to the native `depose-dictation-edge` helper installed beside `depose` (typically `~/.local/bin/depose-dictation-edge`) to avoid Python startup latency on every press and release:

```sh
depose-dictation-edge start   # key press
depose-dictation-edge stop    # key release
depose-dictation-edge cancel  # stop the take and keep its audio, without transcribing or pasting
depose-dictation-edge start-audio  # key press that records an audio note
depose-dictation-edge audio        # switch the take being recorded to an audio note
depose-dictation-edge flip         # for this take only, swap stop-on-release and latched
depose-dictation-edge paste   # reinsert the latest transcript in the focused field
depose-dictation-edge recover     # open recording history, retry and paste
depose-dictation-edge dictionary  # open the dictation dictionary
depose-dictation-edge collect     # collect edits from a fresh selection
```

### Hold, toggle or auto

`start` and `stop` always report the physical key press and release. The `[dictation] trigger` setting decides what they do:

```toml
[dictation]
trigger = "auto"                    # "auto" | "hold" | "toggle"
tap_ms = 300                        # 100 to 1000
latched_silence_stop_seconds = 90   # 0 disables
```

- `hold` records while the key is down and stops on release.
- `toggle` starts on one press and stops on the next; releases are ignored.
- `auto`, the default, behaves like `hold` for a held key. A release less than `tap_ms` after the press latches the take instead, and the indicator caption shows that it is locked. The next press stops the latched take, and its release is ignored.

A latched take stops by itself after `latched_silence_stop_seconds` of continuous silence. That stop keeps the audio, does not transcribe or paste it, and shows "Stopped on silence"; retry or paste it from recording history. The setting is read at each press, so a change applies from the next take. Edges carry the helper process's start tick, so a release measured against its press is unaffected by delivery order.

`flip`, sent while the key is held, swaps the behavior for the current take only and leaves the setting alone. A take that would stop on release latches instead, so the next press finishes it. A latched take, as under `toggle`, stops when the key is released.

`cancel` applies to file and live routes alike: capture stops, the audio stays in history, and nothing is transcribed or pasted.

### Deliver the recording as audio

An audio note delivers the recording itself instead of a transcript, for destinations that listen to audio. `start-audio` is a key press that begins an audio note; while a take is latched it stops that take as an audio note. `audio` switches the take being recorded. An `audio` edge pressed during a take but delivered after its release still applies, as long as transcription of that take has not begun. The switch is one-way.

An audio note is never uploaded for transcription. On a live route the stream ends at the switch, so billing stops there, while capture continues locally. When recording stops, the take is exported as an `.ogg` voice note and pasted as a file (see [Voice notes and audio export](#voice-notes-and-audio-export)). The indicator shows "Audio note" while recording and "Audio attached" after delivery.

```toml
[dictation]
audio_transcript = "local"   # "local" | "off"
```

With `audio_transcript = "local"` and a local fast model installed (`depose model install fast`), the take is also transcribed on this machine and the text is pasted after the file. This never uses a network route, so it has no charge. The transcript is skipped in terminals and Emacs, where the pasted path and text would run together. Without a local model, the audio is delivered alone and the caption says so.

`depose dictation start`, `depose dictation stop`, `depose dictation cancel`, `depose dictation audio` and `depose dictation paste` speak the same socket protocol; `depose dictation start --audio` begins an audio note as portable CLI fallbacks when native helpers are not installed. Use compositor bindings that suppress repeats and consume the key. A key press selects the setup for the take. Release queues the completed recording with that selection. The selected route, dictionary, ZDR policy, and any configured dictation daily or per-request caps apply. The content-free `depose usage` receipt is separate from the recording. The desktop recorder sends file-based takes directly to the transcription engine; the HTTP service is for separate REST clients.

## Live transcription

The native desktop recorder can stream speech to OpenRouter as you hold the
key. A live take sends audio **during recording**. The ordinary dictation setup
uses recorded files, with MAI-Transcribe 2 first and Scribe v2 as its protected
fallback. The fast key selects local Parakeet independently.

Run `depose model list --published` for the [published comparison](transcription-catalog.md#published-openrouter-inventory).
The two live model IDs are `openrouter:elevenlabs/scribe-v2-realtime` and
`openrouter:elevenlabs/scribe-v3-live`. Both return text only. A live setup is
specific to native capture. HTTP, file transcription and replay use file models.

### Enable a live setup

Use an OpenRouter key with Global region and Realtime alpha access.
Depose checks the endpoint metadata, the [ZDR inventory](https://openrouter.ai/api/v1/endpoints/zdr)
and the public model page in parallel before each paid connection, reusing
unauthenticated HTTP connections across live takes without caching verification
results or opening standby connections. The selected model must have one active
ElevenLabs endpoint, explicit `safety_retention: false` in that inventory and
the expected session tariff. The connection allows only ElevenLabs and
disables provider fallback. Missing or conflicting evidence blocks the session.

For endpoint-level verification, put the same exact route ID in both fields
in the [settings file](../README.md#the-request), merging any existing tables.

```toml
[dictation]
live_zdr_endpoint = "openrouter:elevenlabs/scribe-v3-live"

[setups.live.routing]
model = "openrouter:elevenlabs/scribe-v3-live"
```

The [Realtime alpha API](https://openrouter.ai/docs/guides/overview/multimodal/realtime)
has no per-connection ZDR switch. Public checks describe the published
endpoint at connection time. They cannot enforce a workspace policy or
detect a change between verification and routing. For server-side enforcement,
use an OpenRouter ZDR-only guardrail. If the workspace enforces ZDR, the
alternative setting `live_zdr_workspace = true` confirms that policy for
all supported live setups. Both modes require the same endpoint checks.

Choose it with `depose dictation route set live`. Restore the configured
dictation setup with `depose dictation route reset`. The existing OpenRouter
key store, cloud permissions, retention and service limits apply. One optional
two or three letter lowercase language code is supported. Live requests
reject prompts, keywords, dictionary uploads and extra transcription features.
Local dictionary replacements apply only to the final result.

In `depose dictation indicator`, switch **Live transcript** on or off, choose
**2 lines** (default) or **3 lines**, and select **Save**. It defaults to off.
When enabled, live speech wraps by measured width inside the compact bubble
above the fixed waveform pill, expanding upward to the chosen line limit while
older lines gently roll away and the newest words remain legible. The switch
controls only the live caption, independently of routing, streaming and final
delivery. Sample text in the customizer and **Test on Overlay** demonstrates
the multi-line wrap and line limit without a microphone or connection.
A visible caption can be seen by other people and screen sharing software.

### Delivery, cancellation and cost

Each press uses one manually committed session. A bounded queue feeds 48 kHz
mono signed 16-bit little-endian samples in parallel with the private Opus
recording. The initial recording checkpoint, daily reservation and durable
possible-charge marker precede the connection. A crash during capture can
leave less recoverable audio than the provider received.

[Scribe can automatically commit long segments](https://elevenlabs.io/docs/eleven-api/guides/how-to/speech-to-text/realtime/transcripts-and-commit-strategies)
even in manual mode. Depose requests intermediate commits at quiet frames
after 22 seconds or at 27 seconds of continuous speech. The preview can
pause briefly while Depose buffers two seconds of following audio to avoid a
short final segment. Intermediate text stays in memory. Only after the
recording seals and the provider confirms the final segment can the complete
transcript enter storage and the normal focus-checked paste path. Provisional
text stays out of history, receipts, status, teaching and clipboard delivery.

Run `depose dictation cancel` while recording to stop the live session and
keep the audio without pasting, as on any route. Cancellation cannot recall audio already sent.
A disconnect, unexpected commit, queue overflow, timeout or failed seal keeps
the recording for inspection. There is no automatic reconnect or second
upload. To retry, select a cloud file setup explicitly, for example
`depose dictation retry TAKE_ID --setup dictation --accept-possible-charge`.
Use that flag only when a further charge is acceptable.

Live dictation uses a single [OpenRouter session](https://openrouter.ai/docs/guides/overview/multimodal/realtime#limits).
Its 30-minute ceiling applies to connection time. Startup, pauses, and the
final reply share that window. Depose keeps seven seconds for shutdown.
A 30-second buffer limits the backlog of unsent audio. As frames leave the
queue, space becomes available for more audio.
The connection has 15 seconds to open, Scribe has 10 seconds to acknowledge
startup and each requested segment commit has five seconds to return.
Only a complete final transcript is eligible for delivery. A limit or network
failure leaves the local recording available in [history](#dictation-history).

The initial authorization covers 72 seconds including a seven-second
shutdown margin ($0.0044 at $0.22 per session hour). After the first minute,
Depose reserves another 36 seconds ($0.0022) at a time for the same
connection. Both the request ceiling and the daily ledger must allow each
extension. A refusal leaves the current authorized window available for
finalization. The daily ledger retains the conservative cumulative estimate
after a connection attempt. Connection time includes silence. The provider
may temporarily hold $0.50 of balance. A local timeout cannot guarantee a
provider's final bill.

### Interpreting a stopped live stream

With live preview enabled, a stream failure replaces provisional words
with the reason and **still recording locally**. Release the recording
key to finish saving. The final status and **Needs attention** in
[dictation history](#dictation-history) identify the failure. A recording
or storage failure can prevent saving and takes precedence over a stream
failure. The recorder never submits an automatic file retry.

| Message | Meaning |
| --- | --- |
| Live session deadline reached | The local connection deadline left time for shutdown. |
| Remote session limit reached | Scribe or OpenRouter explicitly ended the session for duration. |
| Live request budget or daily budget too low | The next reservation would exceed the corresponding ceiling. |
| Local audio buffer full | Audio accumulated faster than the connection could send it. |
| Live gateway error (502) or live service unavailable (503) | The connection request failed before streaming started. |
| Segment or final transcript timed out | A requested commit did not arrive in time. |
| Incomplete transcript | Coverage was incomplete. This status alone cannot identify why. |

Only predefined reasons and numeric timings are recorded. Raw server
messages and provisional transcripts stay private. Older records retain
the cause information available at capture time.

### Programmatic consumption

`depose.live.LiveSession` accepts a fresh routed `Take`, an `AudioBuffer`,
the same `Routes` used to select the take, and an `on_revision(str)` callback.
Each callback replaces the entire current hypothesis and can clear it with an
empty string. Return promptly on the stream thread. Run
`session.checkpoint(history, stopped)` on a worker beside the recording,
call `session.start()`, and feed the same PCM to `audio.feed(block)` and the
private recorder. At release signal `stopped`, drain and sync the recorder,
then call `audio.seal()`. Require checkpoint success and `session.result()`
before using final text. On failure call `session.cancel()`. In either case
`session.wait()` returns the take with its current exposure marker.
This interface performs no desktop operations. Consumers own retention and
delivery and must treat every revision as provisional.

## Select the microphone

By default, dictation captures from PipeWire/PulseAudio's `@DEFAULT_SOURCE@`. To pin a specific input source, set `source` under `[dictation]` in `config.toml`:

```toml
[dictation]
source = "front_mic_mono"
```

The recorder reads `source` fresh on each key press, so changes apply to the next take without restarting `depose-intake.service`. When an explicitly configured source is missing or disconnected, capture refuses to fall back to a different device and reports the unavailable microphone on the indicator.

```sh
depose dictation mic
depose dictation mic show --json
depose dictation mic list
depose dictation mic set front_mic_mono
depose dictation mic reset
depose dictation mic build
```

`depose dictation mic` (or `mic pick`) opens the native Wayland dropdown picker, lists available input sources alongside **System default**, and updates `[dictation].source` in `config.toml` while preserving unrelated settings and comments. `mic set` verifies that the source exists unless `--force` is passed. `mic reset` returns to the system default source. `mic build [DIR]` builds the `depose-mic-picker` binary into `DIR` (default `~/.local/bin`); otherwise Depose builds and caches it privately on first launch.

## Teach a spelling

Bind `depose-dictation-edge dictionary` to one shortcut and
`depose-dictation-edge collect` to another. The CLI equivalents are
`depose dictation dictionary` and `depose dictation collect`.
The service prepares the dictionary window while hidden. Opening it selects
the latest available text without reading the clipboard or submitting audio.
Saving changes affects future dictation. The destination text and original
take stay as they were.

* **One term**. Select a phrase in the displayed transcript, then type the
  correct spelling. Add additional misheard versions with **+**. Typing an
  existing saved term appends new phrases without overwriting existing ones
  (deduplicating case-insensitively). The preview uses the
  [personal dictionary matcher](personal-dictionary.md). Choose **New term** to
  work without a recording or **Saved terms** to inspect, edit or remove
  existing phrases.
* **Full text**. Edit the displayed copy or paste the corrected passage. All
  changes start unchecked and ignored. Checking a replacement enables
  **Auto-replace** for future dictation (or **Stop replacing** when undoing a
  prior automatic replacement, and **Example only** for pure additions,
  deletions or non-rule spans). Open a row's menu to switch to **Example only**,
  **Trim to shorter phrase**, or **Ignore**. **Uncheck all** clears all
  selections.
* **Choose dictation**. The source button offers recent takes and a group
  of up to three consecutive deliveries to the same window within two minutes.
  Search retained takes by words, local time or take ID. With
  `transcript = "after_paste"`, only the latest retired text is available in
  memory.

The default scope is **Dictation only**. Select **Dictation and voice notes**
to include the `notes` setup used by Tray. Saving a local rule grants no
provider upload permissions. The helper requires confirmation before narrowing
an existing broader entry, including its associated spelling hints. Use the
CLI to administer other setups or independent grants for the same term.

### Collect after editing in another application

Select the changed passage with some unchanged words on both sides, then
press Collect within 15 seconds of selecting it and within two minutes of
delivery. Only a new Wayland primary selection associated with the focused
delivery window is eligible. The service observes offers and requests text
only on invocation. The ordinary clipboard stays untouched. Some applications
do not publish a primary selection. For a short name, stale selection, changed
window or uncertain alignment, open the helper and select the source directly.

Collect keeps only matched differences in a private queue in recorder memory
(up to 32 groups). Open **Review** to keep, discard or promote them. Closing
the helper leaves unconfirmed collections pending until reviewed or the
recorder exits. Explicit examples are stored under
`$XDG_STATE_HOME/depose/dictation-edits` (up to 256 groups and 1 MiB). Delete
an example in Review. Repeated edits never install a rule automatically.
When an edit reverses a known automatic correction, **Stop replacing** can
move that phrase to review. The recorder keeps the original applied spans
in memory for recent deliveries. There is no extra raw transcript archive.

## Switch between cloud and local dictation

The native model picker is in `depose dictation recover` under **Models**.
The matching CLI accepts a setup name or an exact catalog file model ID,
for example `depose dictation route set openrouter:microsoft/mai-transcribe-2`.
The selection is stored separately from the settings file. Use
`depose dictation route reset` to return to the configured default.

For one fast local take, run `depose model install fast` once, then use
`depose dictation start --fast` and the usual `depose dictation stop`.
A separate push-to-talk binding can pair `depose-dictation-edge start-fast`
with `depose-dictation-edge stop`. The next ordinary press uses the previously
selected setup. `depose dictation model preload --fast` warms Parakeet without
changing the selected route. Use `depose dictation model unload` to release
GPU memory. A missing local model cannot trigger a cloud fallback.

Run `depose dictation latency --limit 50` for a content-free report of recent
timed pastes from the user journal. Add `--json` for numeric aggregates.
Stages overlap. Encoded audio can be validated while recording storage syncs.
A cloud upload waits for successful audio and metadata checkpoints, daily cost
reservation and a durable exposure record. Delivery waits for the saved text.
A long storage stall can still delay both. CPU and I/O weights give the recorder
a larger share among competing sibling services where the controllers apply.

For offline Parakeet dictation, run `depose model install fast` and
`depose dictation route set fast`. Use `depose dictation model preload`
to load it before recording. `depose dictation route reset` restores the
default setup.

Use a named setup from the daemon's configuration for other models. For example, on a machine
with a verified faster-whisper CUDA runtime and the `large-v3` model:

```toml
[setups.local_dictation.routing]
backend = "local"
model = "local:faster-whisper:cuda:large-v3"
```

```sh
depose dictation route show
depose dictation route set local_dictation
depose dictation route reset
```

The selection survives a service restart. Reset restores the default
`dictation` setup. A switch applies to the next recording. An active or queued
take keeps the routing selection from key-down. If its named setup is removed
or its routing settings change before inference, the recorder saves its audio
and reports a settings issue. Local dictation refuses network dispatch,
including retries when the model cannot run. This selection applies to the
desktop recorder. HTTP clients continue to select their setup in each request.

## Dictation history

Desktop file dictation, including MAI, splits long audio into processing
chunks. A chunk duration is a per-request boundary. A failed chunk blocks
delivery of the entire transcript. The separate [HTTP upload limits](dictation-service.md)
apply only to the REST service.

Open `depose dictation recover` from a compositor shortcut while the desired
destination has focus. The native window uses the installed dictionary
helper in recovery mode. Float and center the `depose-dictation-recovery`
window to keep the original destination in place.

- **Recent** lists private takes by local time and status. **Needs attention**
  filters out successful deliveries. Use the arrow keys or Tab to navigate,
  Enter to choose, and Escape to go back or close. Transcript text appears
  only after choosing a take. **Play audio** uses FFplay on the local file.
- **Paste text** inserts the selected transcript without transcription.
  The window closes first. Delivery requires the original window to regain
  focus and the transcript to remain unchanged. Check for an existing paste
  before repeating a delivery with uncertain status.
- For audio without text, choose a compatible file setup and select
  **Transcribe locally** or **Upload & transcribe**. The upload button
  authorizes that cloud attempt, including a possible repeat charge. A
  recorded local route stays local and a recorded cloud route uses a cloud
  file setup. This selection applies only to the retry. Review the saved
  result before choosing whether to paste. Closing the window leaves a
  queued retry running without automatic delivery.
- **Models** changes future recordings. Choose **Cloud**, **On device**,
  or **Setups & live**, select a row, then choose **Use for new recordings**.
  The file model list uses the same inventory and availability checks as
  `depose model list`. A selected model stays pinned. Cloud dictation
  requires a ZDR-qualified route. A local selection forbids network access.
  Live sessions require an explicitly configured live setup. **Choose retry
  model** on a recording only changes that one attempt. It never starts an
  upload or changes the default.
- **Tools** shows the current route and opens microphone selection, indicator
  customization or the dictation dictionary.

## Recordings, transcripts and retry

Each take has a private directory under `$XDG_STATE_HOME/depose/dictation` (default `~/.local/state/depose/dictation`). `audio.opus` is mono Ogg Opus targeting 24 kb/s. Audio is encoded while the key is down. A sealed fresh take uses the captured PCM peak for silence detection. Recovered and external audio are checked after decoding. The engine can send compatible short recordings as captured, and applies the route's chunk planner to longer files. The transcript on disk contains the text offered for paste, including dictionary corrections.

Run the dictation daemon with `depose dictation daemon --config PATH` or set
`DEPOSE_CONFIG` in the daemon's environment to select a different config.
Socket clients use the running daemon's configuration for capture,
transcription, and paste.

Delivered takes keep their audio and transcript until a retention policy or
a delete removes them. Cleanup is opt-in, through this table in
`$XDG_CONFIG_HOME/depose/config.toml`:

```toml
[dictation.retention]
audio = "forever"        # "forever", "30d" (any 1d to 3650d) or "after_paste"
transcript = "forever"   # same values as audio
voice_notes = "forever"  # "forever" or a day window; voice notes have no paste
```

Every value defaults to `"forever"`. `after_paste` removes that kind as soon
as the take is delivered. A day window removes it once the delivery is older
than that many days. With both audio and transcript removed, the take
directory goes too. A shorter audio window with `transcript = "forever"`
keeps the text of every delivery. `voice_notes` covers the `.ogg` files in
`$XDG_STATE_HOME/depose/voice-notes`, aged by modification time.

A take carries the audio and transcript values in force when it was
recorded, and `after_paste` follows those values. Day windows follow the
current configuration, so a window added later also covers earlier
deliveries. The daemon applies day windows when it starts and once a day
while it runs. No rule touches a take that is recording, queued, processing,
failed, interrupted, ready or awaiting paste confirmation; age counts only
from a successful delivery, so a take with no recorded delivery time is
outside every day window.

`keep_history` remains accepted in `[dictation]`: `true` keeps everything and
`false` sets `audio` and `transcript` to `"after_paste"`, retiring each take
on successful dispatch. Set either `keep_history` or the retention table; a
config with both is refused. A write-free dictation setup is incompatible
with recording into the recovery store.

`depose dictation status` reports the active policy and the bytes held by the
take and voice-note directories. To forget one recording without changing
the policy, run `depose dictation delete TAKE_ID` or choose **Delete
recording** on a take in the history window and press it again within three
seconds. A take that is still recording, queued or processing cannot be
deleted.

```sh
depose dictation status
depose dictation list
depose dictation delete TAKE_ID
depose dictation retry TAKE_ID
depose dictation retry TAKE_ID --accept-possible-charge
depose dictation paste
depose dictation paste TAKE_ID
depose dictation paste --audio [TAKE_ID]
```

`paste --audio` pastes a saved take's recording as a file, as an audio note does, without transcribing it again; without an ID it uses the newest take that still has audio. The recovery window offers the same action as **Paste as audio**, and `depose-dictation-edge paste-audio` binds it to a key.

`list` prints IDs, directories, status and any recorded failure. `retry` can recover the complete pages of an interrupted recording alongside its original. Samples still in the microphone or an incomplete page can be lost on abrupt termination. If a provider attempt may already have been sent, a new paid attempt requires `--accept-possible-charge`. Local credential failures (such as a locked GPG or Secret Service key store) happen before exposure is recorded, so retrying those saved takes does not require `--accept-possible-charge`. To retry with a different setup of the same local or network class, pass
`--setup NAME`. For an older recording with no saved routing decision or
evidence of a cloud attempt, pass `--accept-network-upload` to authorize a
network retry. A saved transcript can be pasted again without transcribing. Restarting the service never automatically repeats an upload or paste.

### Unlock a saved key

If live dictation shows **GPG locked**, `pass` needs your GPG passphrase
to read the saved OpenRouter key. This can happen after a restart or when
the passphrase cache expires. Choose **Unlock GPG** in the desktop
notification or run `depose key unlock openrouter`. Enter the GPG
passphrase in the system prompt. A locked desktop keyring has its own
**Unlock keyring** action. The indicator shows the command even when
desktop notifications are unavailable.

Unlocking prepares the next live recording. Audio from the failed take
stays local. To transcribe that recording separately, use
[dictation history](#dictation-history) or the explicit
[file retry command](#delivery-cancellation-and-cost). A missing key, a store timeout and provider rejection have
separate messages. Only an explicit unlock action starts a prompt.

For file dictation, notification servers with action support offer
**Unlock & retry** and **Unlock only**. A retry pastes into the original
window if it still has focus. Otherwise the transcript remains ready for
`depose dictation paste`. Successful delivery clears the notification.

Paste is addressed to the original window after a fresh focus check. Running `paste` or `retry` explicitly chooses the currently focused window. The shortcut is sent as soon as the transcript is durable. Clipboard restoration runs after dispatch. For shortcut delivery, the compositor acknowledges the key dispatch. The application controls whether the focused field consumes it. Depose preserves up to 8 MiB of clipboard data, including the separate text, HTML and private formats a browser can offer together. Offers that exceed the limit are left untouched. A second dictation waits through the first paste’s 300 ms hold and restoration before borrowing the clipboard. Depose restores the original selection only while it still owns the temporary offer. Copying something else during that interval takes precedence, even when the new text is identical to the dictation. The indicator identifies a focus change, an unavailable clipboard or a refused shortcut. A saved take can be opened from its listed directory or pasted into the intended window without another upload.

## Voice notes and audio export

A voice note is a take's recording placed where other applications can pick it up. Voice notes live in `$XDG_STATE_HOME/depose/voice-notes` (default `~/.local/state/depose/voice-notes`), a directory with mode 0700. Each is named after the local time the take began and the last 12 hexadecimal characters of its take ID, as in `2026-12-18T22-38-20-0123456789ab.ogg`. The note is a hard link to the take's `audio.opus`, so it costs no extra space; where the filesystem refuses the link, it is a private copy instead. Exporting the same take again returns the same file. The name always ends in `.ogg`: the bytes are Ogg Opus, and some providers refuse a `.opus` extension while accepting the same bytes as `.ogg`.

When a voice note is pasted, one clipboard selection offers the file in several representations:

| Type | Body |
| --- | --- |
| `text/uri-list` | `file://` URI with percent-encoded path, ending in CRLF |
| `x-special/gnome-copied-files` | `copy`, a newline, then the same URI |
| `text/plain`, `text/plain;charset=utf-8` | the absolute path |

An application that accepts files, such as a chat composer or a file manager, takes the URI and attaches the file. Terminals and plain text fields take the path. The shortcut for the focused application is the same one used for transcripts. Emacs and configured insertion commands receive the absolute path as text. The temporary selection and the restoration of the previous clipboard follow the same rules as a transcript paste.

`depose dictation export` writes a voice note from the command line and prints its absolute path. It reads the take directories directly, so it works without the daemon.

```sh
depose dictation export last
depose dictation export TAKE_ID --format wav --to ~/exports
```

`last` selects the newest take with a recording; a take without audio is refused. `--format` accepts `ogg` (the default, the voice note itself), `wav` (16 kHz mono 16-bit PCM), `mp3` (48 kHz mono, 64 kb/s) and `flac` (48 kHz mono). Formats other than `ogg` first export the voice note, then convert it with FFmpeg, reading local files only, into a file with the same name and the new extension. `--to DIR` selects the output directory, by default the voice-note directory. For `ogg`, `DIR` must be private to the user; a missing directory is created with mode 0700.

## Application-specific insertion

Depose captures the Hyprland window address, PID, initial and current application classes, and XWayland flag at key-down. It rechecks the destination before delivery. Browsers such as Firefox and Zen receive an addressed Ctrl+V. Known terminals receive Ctrl+Shift+V. To see the class IDs available for configuration, run `hyprctl -j clients | jq '[.[] | {class, initialClass, xwayland}]'`.

Emacs receives literal UTF-8 through the same-user Unix server socket belonging to its PID. The editor confirms a unique focused graphical frame and inserts at point in its writable editing window. An active region follows Delete Selection mode. In buffers with undo enabled, one undo reverts the insertion. The kill ring and system clipboard are untouched. Minibuffers, unibyte buffers, ambiguous focus and unavailable servers leave the transcript available for reinsert. Standalone Emacs can enable its local server with `M-x server-start`. This route works independently of the display's clipboard bridge.

In the Depose `config.toml`, each `[dictation.paste."APPLICATION"]` table overrides one application. Matching uses exact class names, case-insensitively. The current class takes precedence over the initial class, followed by the built-in defaults. Set one delivery action per table.

```toml
[dictation.paste."com.example.Editor"]
shortcut = "SHIFT+Insert"

[dictation.paste.emacs]
method = "emacs"
server = "def"

[dictation.paste."com.example.ScriptableEditor"]
command = ["/absolute/path/to/insert-text"]
```

Emacs server discovery is automatic. To pin a socket, set `server` to its name or its absolute path in a private directory. Shortcuts accept a keysym and optional CTRL, SHIFT, ALT and SUPER modifiers. Custom commands receive the transcript on standard input, plus `DEPOSE_WINDOW_ADDRESS`, `DEPOSE_WINDOW_PID`, `DEPOSE_WINDOW_CLASS`, `DEPOSE_WINDOW_INITIAL_CLASS` and `DEPOSE_WINDOW_BACKEND` (wayland or xwayland when reported). Depose executes the argument array directly. The command should address that window and exit successfully only after accepting the text. A nonzero exit or timeout leaves delivery unconfirmed, so Depose waits for an explicit reinsert.

`depose dictation paste` selects the most recent original take with nonempty text. Place focus where you want it and invoke the command from a desktop binding. A kept transcript survives a restart. With `transcript = "after_paste"`, the latest successfully delivered text stays in daemon memory until a newer text replaces it or the daemon exits. Undelivered takes remain recoverable on disk. `paste TAKE_ID` selects a particular saved take. Both forms use existing words and incur zero inference spend. Each invocation is an explicit insertion, including when the application may already have accepted an earlier attempt.

## Timing and idle memory

The recorder writes one content-free timing record to its service journal after each finished attempt. Read it with `journalctl --user -u depose-intake.service -o cat`. Each record identifies the take, outcome, and measured intervals in milliseconds. The release clock starts when the recorder handles key-up. Admission marks the pre-upload spend check for cloud dictation or completed resource admission for local dictation. Text marks the completed reading, and paste marks acknowledgment of the addressed shortcut. The record can include time from release to text and durations for audio checking, preparation, route resolution, route observation, preflight, resource admission, process launch, model loading and inference. Route resolution and route observation can overlap. Process launch measures starting the worker process, while model and inference durations come from the worker. Unreached stages have no timing value.

Cloud dictation receipts and native journal records can include up to eight
attempt summaries with the route, status, observed HTTP phases and backoff.
The receipt can also include upstream provider observations if OpenRouter
reports them through generation metadata. Audio, transcript text, request
headers and provider error bodies are excluded from these timing summaries.

A desktop setup that names a local faster-whisper or Parakeet model preloads it in the
background after capture starts. The worker stays resident across takes without
an idle deadline, including while a take uses a cloud route. It releases the
model on explicit unload, recorder shutdown, or replacement by an incompatible
local model. CUDA reuse checks free memory on the same GPU. If admission fails,
the take stays available for retry. When no local model is loaded, the stateless
inference worker and its HTTP connection pool stay warm for up to 300 seconds of
idleness to avoid cold startup and TLS handshakes between consecutive cloud
takes; per-take credentials from external stores are still resolved per take
and never cached across takes.

Under `[setups.NAME.service]`, set `warm_seconds = 0` to use a worker that exits
after each take. Values from 1 to 3600 set an idle lease in seconds. Set
`preload_on_start = false` to defer loading until inference.

```sh
depose dictation model status
depose dictation model preload
depose dictation model unload
```

Manual preload requires a setup naming a local faster-whisper or Parakeet model with
residency enabled and returns while loading runs in the background. Status
shows the process and last memory admission when resident. A null idle
deadline means the worker has no automatic expiry. Unload waits for previously
queued transcription and paste to finish, then reaps the worker. The next take
can load the model again from the installed files.

Pending receipt reconciliation can finish separately from paste. An interrupted
recording remains in its take directory. The list command reports the stage
that failed, and retry salvages playable Opus pages before transcribing.
