# yt-transcribe

Cloud-first YouTube transcription CLI for agent workflows.

The command downloads audio with `yt-dlp`, chunks it with `ffmpeg`, sends the
chunks to a speech-to-text provider, and writes deterministic local artifacts:

- `transcript.md`
- `segments.jsonl`
- `meta.json`
- `usage.json`

## Install

```bash
uv sync
uv run yt-transcribe --help
```

System commands required:

```bash
yt-dlp --version
ffmpeg -version
```

## Quick Start

```bash
uv run yt-transcribe 'https://www.youtube.com/watch?v=...'
```

The default backend is `auto` with the `best` preset. It chooses the first
configured provider/model from the preset list. See
[docs/stt-presets-2026-07-05.md](docs/stt-presets-2026-07-05.md) for the dated
model table and rationale.

Check credential lookup without touching YouTube or calling a paid API:

```bash
uv run yt-transcribe --check-auth
uv run yt-transcribe --backend openrouter --check-auth
uv run yt-transcribe --list-presets
```

Useful variants:

```bash
uv run yt-transcribe --preset best URL
uv run yt-transcribe --preset cheap URL
uv run yt-transcribe --preset fast URL
uv run yt-transcribe --timestamps exact URL
uv run yt-transcribe --diarize URL
uv run yt-transcribe --backend openai --preset best URL
uv run yt-transcribe --backend openrouter --preset best URL
uv run yt-transcribe '/path/to/already-downloaded-video.m4a'
uv run yt-transcribe '/path/to/video.info.json'
uv run yt-transcribe --info-json '/path/to/video.info.json' '/path/to/video.m4a'
```

`--quality best` is kept as a compatibility alias for `--preset best`.
`--quality fast` is kept as a compatibility alias for `--preset fast`.

## Inputs and Outputs

For URL inputs, `yt-transcribe` asks `yt-dlp` for metadata, downloads a temporary
audio file, chunks it under a temporary directory, uploads each chunk, and then
removes the temporary media files after the transcript is written. Use
`--keep-temp-media` to leave that temporary directory in `/tmp` for debugging.

For local inputs, pass either a media file or a yt-dlp `.info.json` sidecar. When
the sidecar exists beside the media file, the CLI uses it automatically. This is
meant to work with files downloaded by `yt-dlp --write-info-json`, including the
local `--archiver` preset shape:

```text
%(webpage_url_domain)s/%(uploader,channel,uploader_id).40B __ %(upload_date>%Y-%m-%d,epoch>%Y-%m-%d)s __ %(title).150B [%(id).45B].%(ext)s
```

Transcript output directories use the same identity fields, but as a directory
for transcript artifacts:

```text
~/.local/share/yt-transcribe/<domain>/<uploader> __ <date> __ <title> [<id>]/
```

`responses/` is intentionally persistent so retries do not repay for chunks that
were already transcribed. Downloaded audio and generated media chunks are
temporary by default.

## Timestamp Detail

OpenRouter STT models currently return plain transcript text through this CLI,
so their timestamps are chunk-level only. With the default 20-minute chunk size,
a short video may produce one transcript block such as `[00:00-13:59]`, not
sentence-level timestamps. Lower `--chunk-seconds` for coarser navigation points.

Use `--timestamps exact` when segment timestamps matter more than model choice.
That mode forces OpenAI `whisper-1` because it can return provider segment
timestamps. Use `--diarize` when speaker labels matter.

## API Keys

Secret lookup order is:

1. Command-specific environment variable:
   - `YT_TRANSCRIBE_OPENAI_API_KEY`
   - `YT_TRANSCRIBE_OPENROUTER_API_KEY`
2. Provider environment variable:
   - `OPENAI_API_KEY`
   - `OPENROUTER_API_KEY`
3. Command-specific key command:
   - `YT_TRANSCRIBE_OPENAI_API_KEY_CMD`
   - `YT_TRANSCRIBE_OPENROUTER_API_KEY_CMD`
4. Freedesktop Secret Service through `secret-tool`
5. Netrc/authinfo files:
   - `~/.authinfo.gpg`
   - `~/.authinfo`
   - `~/.netrc`

For `.authinfo`, use one of these entries:

```netrc
machine api.openai.com login apikey password sk-...
machine openrouter.ai login apikey password sk-or-...
```

The unencrypted file must be readable only by your user, for example `0600`.

## Secret Recommendations

For this kind of programmatic CLI usage on Linux, prefer an encrypted secret
source over a plaintext shell startup file or a project `.env`.

Good options:

- `pass` or another GPG-backed password-store, called via
  `YT_TRANSCRIBE_OPENAI_API_KEY_CMD='pass show api/openai'`
- Freedesktop Secret Service with `secret-tool`, if your graphical session keeps
  it unlocked
- `~/.authinfo.gpg` if you want compatibility with Emacs tooling

Plain `~/.authinfo` with `0600` permissions is acceptable for local-only use, but
it is not the best long-term home for paid API credentials.

Store a Secret Service item like this:

```bash
secret-tool store --label='yt-transcribe OpenAI API key' \
  service yt-transcribe provider openai
```

For OpenRouter, use `provider openrouter`.
