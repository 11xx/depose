# Native-frame gate parity

The region gate consumes phonotope's digest-verified AED sidecar.
`options.vocal_evidence` binds the track descriptor and
frame grid to an exact run-length view of speech/singing scores and trust.
The retained native sidecar supplies the complete column matrix.

For frame `i`, the half-open sample cell is
`[origin_samples + i * hop_samples, min(origin_samples + (i + 1) * hop_samples, samples))`.
Both speech and singing must fully contain that cell in a present or absent
state. Uncertain or unevaluated states and overlap with uncovered spans prevent
trust. The vocal score is `max(speech, singing)` from the native binary32 row;
music does not participate. The threshold comparison uses binary32 precision,
matching the qualification array comparison.

Continuous trusted, below-threshold runs qualify only when their sample duration
meets the minimum. Interior low runs at most the bridge duration stay selected;
high-score islands never join low runs. Padding preserves both ends of each
candidate, including recording edges. Durations use `round(seconds * 16000)`;
the minimum is measured before padding. A run must contain more than twice the
padding to exclude any samples. Failed, missing and unavailable AED evidence
cannot establish absence.

The consumer also retains frames overlapping detector-classified vocal presence,
unknown classification or uncertain selection. Phonotope's score/trust rule can
skip a trusted present frame below the consumer threshold; the presence veto
keeps it selected. This is a conservative restriction of the qualified rule.

Gate and observe retain the same `vocal_track` and `would_skip` spans. Observe
selects the full input. Excluded regions retain their supplier labels and record
the policy, candidate span before padding, half-open frame ranges, and native
vocal minimum/maximum/mean. The mean weights each overlapping hop by its clipped
sample length. Benchmark arms and their hypothetical skips use `RegionSegmenter`
over that same evidence.

## Golden vectors

[frame-parity.json](../tests/fixtures/regions/frame-parity.json) contains 81
skip-policy vectors and 13 trust vectors. Expected spans come directly from
phonotope's `tools/qualify/policy.py::skip_spans`, executed in that directory's
uv project with its pinned NumPy 1.26.1. Its `detect.py::read_track` checks the
native track digests before the oracle reads scores. The fixture records the
oracle source digests, executable digest/version, and each verified bundle's
manifest/evidence identities.

Twelve bundles use deterministic synthetic score recipes. Phonotope's real
`verify` command accepts their native tracks, states, segments and projections.
The thirteenth uses real CPU `detect` over 36 seconds plus one sample of generated
digital silence. Its retained compressed bundle uses a generic CPU identity;
`verify` checks that bundle after the metadata projection. No fixture contains
recorded media or a transcript.

Recipes exercise sparse spikes inside a single music partition, speech and
singing, reversed native columns, low-score uncertain bands, uncovered snipped
tails, shifted origins, clipped cells, bridge/minimum boundaries, threshold
equality and binary32 rounding. Additional controls retain a failed score prefix,
omit AED, or contain zero AED frames. The presence-veto vector separately checks
raw oracle parity and the consumer's stricter selection.

Tests reconstruct each recipe, assert its bundle bindings and compare exact
sample spans with the committed oracle outputs. They check native trust
independently of the presence veto and assert matching observe/gate evidence.
Setting `PHONOTOPE_BIN` also verifies every reconstructed bundle with the real
binary.

```sh
uv run pytest -q tests/test_frame_parity.py
PHONOTOPE_BIN=/opt/phonotope/bin/phonotope uv run pytest -q
```

To regenerate the fixture with an existing qualification environment:

```sh
uv run python tests/frame_parity_fixture.py \
  --phonotope /opt/phonotope/bin/phonotope \
  --qualification-directory /srv/source/phonotope/tools/qualify \
  --scratch .fixture-generation \
  --out tests/fixtures/regions/frame-parity.json
```

The oracle subprocess uses `uv run --frozen --no-sync --offline` and disables
Python bytecode writes. Bundle construction and CPU inference stay in the supplied
scratch directory; the qualification checkout is read-only. Model downloads,
GPU inference and recognizer calls are unnecessary for parity verification.
