# Scripted fixture backend

The fixture backend exercises the public transcription commands with synthetic
media and scripted observations. Planning, media preparation, projection,
usage receipts and evidence publication use the same paths as other routes.
The adapter reads JSON in process. It needs no weights, GPU or provider keys,
and makes no inference calls. Use the regular `depose` executable from
the revision under test. FFmpeg and FFprobe are still required for media
preparation.

Select it with `--backend fixture`, request field `routing.backend = "fixture"`,
or `--model fixture:script`. To select it when a caller supplies a named setup,
write this in the test's private
`$XDG_CONFIG_HOME/depose/config.toml`:

```toml
[setups.notes.routing]
backend = "fixture"
offline = true
```

Use `--config PATH` or `DEPOSE_CONFIG` to select a standalone test config.
Pass `DEPOSE_FIXTURE` to the child process as an absolute path to a
regular JSON file, up to 1 MiB. Setting the variable alone does not select the
route. Keep test HOME, XDG directories, scratch space, script and media
private. Run with synthetic inputs in a network namespace, for example
`unshare --map-current-user --net` on Linux.

```json
{
  "schema": "ai-transcribe-fixture/1",
  "windows": [{
    "language": "en",
    "segments": [{
      "text": "Fixture words",
      "start": 0.1,
      "end": 0.8,
      "speaker": "a",
      "words": [
        {"word": "Fixture", "start": 0.1, "end": 0.3},
        {"word": " words", "start": 0.4, "end": 0.8}
      ]
    }]
  }]
}
```

Supply one window per planned chunk, in order. Use seconds relative to each
chunk's padded input. Segment timing and words are optional. Speaker labels
are chunk-local and exposed when requested. `"segments": []` records a
successful empty window. `"failed": true` marks an incomplete window,
including any text it yielded before failure. Use an explicit local media
path and a single fixture reading. Fixture runs use fixed chunks and store any
requested retained audio in the bundle.

For example, with a synthetic file and the script above:

```sh
export DEPOSE_FIXTURE="$PWD/script.json"
depose plan --setup notes --backend fixture --json tone.wav
depose run --setup notes --backend fixture --json tone.wav
depose run --setup evidence --backend fixture --layer words=require \
  --layer speakers=require --keep-source --bundle-dir bundle --json tone.wav
depose evidence verify bundle
depose evidence view bundle
```

A fixture reading exposes route `fixture:script` and zero model spend.
Evidence binds the fixture script and its digest to the observed reading.
The resolved request pins the script SHA-256. Changing the file starts a fresh
reading on the next run. A queued job requires the bytes it was submitted with. Bundle readers can
verify and read the retained members without the fixture environment variable.
`notes` writes a content-free receipt, and `--retention none` leaves no receipt.
