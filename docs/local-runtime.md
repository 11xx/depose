# Owned local transcription assets

The local subsystem owns its Python environment, engine libraries, worker code
and model files. Asset management is separate from the cloud transcription
command and its presets. Status, verification and preflight require no network
and do not import an engine or load a model.

```bash
ai-transcribe local install faster-whisper --profile cuda
ai-transcribe local install faster-whisper --profile cpu
ai-transcribe local status
ai-transcribe models fetch --engine faster-whisper --repo example/whisper-model \
  --revision aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa --name example-model
ai-transcribe models import /path/to/converted-model --name example-model
ai-transcribe models verify example-model
ai-transcribe models verify
```

`local install` explicitly downloads Python and wheels, using `uv` to install
only binary distributions with required hashes. Locks target Linux x86_64,
CPython 3.12.15, faster-whisper 1.2.1 and CTranslate2 4.8.2. The CUDA profile
includes pinned CUDA 12 runtime, cuBLAS and cuDNN 9 wheels; the host supplies
the NVIDIA driver. Installation checks observed distribution versions, copies
the worker package into the environment and writes the runtime identity last.
A repeated installation reuses a verified matching worker or rebuilds an
incomplete, corrupt or different worker installation. A failed rebuild retains
the previous directory. Stop workers before reinstalling their runtime.

Runtime locations are
`$XDG_DATA_HOME/ai-transcribe/local/runtimes/faster-whisper/<lock-digest>/`.
`env/bin/python` runs the worker; `interpreter/` contains the owned Python
distribution. `runtime.json` records installation identity. Each lock in
`src/ai_transcribe/local/locks/` has an input `.in`, hashed requirements `.txt`
and a JSON descriptor pinning the Python build, archive hash, distribution
versions and requirements hash. The lock digest is SHA-256 over canonical JSON
(UTF-8, sorted keys, compact separators, no non-finite numbers).

Resolve requirements explicitly with:

```bash
uv pip compile --no-config --default-index https://pypi.org/simple \
  --python-version 3.12.15 --python-platform x86_64-unknown-linux-gnu \
  --only-binary :all: --generate-hashes --no-header --no-annotate \
  src/ai_transcribe/local/locks/faster-whisper-cuda.in \
  -o src/ai_transcribe/local/locks/faster-whisper-cuda.txt
```

Use the corresponding CPU filenames for that profile. Updating a lock also
requires updating its descriptor's requirements SHA-256 and distribution map.
The Python artifact's size and SHA-256 come from its immutable
[python-build-standalone release asset](https://github.com/astral-sh/python-build-standalone/releases/tag/20261003).
Locks and installed identities use `ai-transcribe-local-runtime/1` with `kind`
equal to `lock` or `installed`. Installed records contain the lock snapshot,
lock digest, worker source digest, Python executable and site-packages paths,
observed versions, a complete file inventory, and an identity digest over the
record excluding `identity_digest`. Inventory entries contain `path`, `size`
and `sha256`; contained runtime symlinks contain `path` and `target` instead.
Workers disable bytecode writes. Extra files, missing files, changed
hashes and symlinks escaping the runtime fail verification.

## Models

`models fetch` is the model subsystem's only network operation. It downloads
the whole repository at an explicit 40-hex commit, checking repository identity,
remote sizes, LFS SHA-256 or Git blob identities, and the complete local file
inventory before publication. A failed or partial download publishes no model
or friendly name. Model files live at
`$XDG_CACHE_HOME/ai-transcribe/models/<manifest-digest>/`; the digest is SHA-256
over the canonical manifest. Downloads and imports stage on the same filesystem
and publish without replacing an existing model.

`models import DIR` requires `DIR/model-manifest.json`. A supplier can create
it offline with `ai_transcribe.local.models.build_manifest(directory, repo=...,
revision=...)` and `ai_transcribe.local.assets.write_json`. This observes the
files and records supplier-asserted repository provenance; it does not verify
that an imported model originated at that remote revision. A supplied manifest
must match every file before anything is copied. Symlinks, path traversal,
unlisted files and digest mismatches are refused.

`ai-transcribe-model-manifest/1` contains `engine`, `repo`, `revision`, `files`
and `licenses`. Every file has a relative `path`, byte `size` and `sha256`.
Licence entries contain their file `path` and full UTF-8 `text`. The required
assets are `model.bin`, `config.json`, `tokenizer.json`,
`preprocessor_config.json` and at least one of `vocabulary.json` or
`vocabulary.txt`. The tokenizer must be a nonempty JSON object and is checked
independently of the weights. Other model files are retained and hashed too.

Friendly names in `$XDG_CONFIG_HOME/ai-transcribe/model-names.json` refer only
to manifest digests. They never name a moving remote branch or tag. Resolve
a friendly name when preparing a request and retain that digest throughout
execution. `verify_model()` verifies the entire manifest and returns its path
and digest; `preflight(profile, model_digest)` verifies the runtime and model
without downloading, importing faster-whisper, or probing a GPU. Typed
`LocalError` instances expose `code`, `detail` and `recovery` (`engine-not-installed`
or `model-not-verified`, naming the appropriate installation or model command).
`local status` reports verified and invalid installations; `models verify`
returns nonzero if any selected manifest fails.

XDG defaults are `~/.local/share`, `~/.cache` and `~/.config`. Management
commands print JSON. No asset command dispatches a transcription request.
