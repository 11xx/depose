"""Exercise an installed Depose fast batch with bounded synthetic recordings."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import signal
import socket
import subprocess
import tempfile
import time
import wave
from collections import Counter
from pathlib import Path

from depose.adapters.local import read_worker_output
from depose.domain import Sha256
from depose.evidence import inspect_bundle
from depose.local.assets import LocalPaths

from local_edit import align
from local_resources import ResourceSampler
from local_scores import units

FILES = 8
SECONDS = 900
MARGIN_MIB = 3328
MODEL = "parakeet-v3"
ROUTE = f"local:scriptrs:cuda:{MODEL}"
SENTENCES = (
    "The silver train arrived before sunrise at the station near the river.",
    "Our neighbors planted yellow flowers along the garden wall last spring.",
    "Please bring a glass of water and a clean towel to the kitchen.",
    "Several fishing boats returned to the harbor after the storm had passed.",
    "The children found a wooden box behind the old library on Monday.",
    "Every morning the baker makes fresh bread for the village market.",
    "A red bicycle was waiting by the front door of the school.",
    "We saw a family of rabbits running across the field at sunset.",
    "The museum will open a new exhibition of paintings in September.",
    "Two white horses were sleeping under the tall trees beside the road.",
    "A strong wind blew the curtains through the open bedroom window.",
    "The music teacher left a blue notebook on the piano after class.",
)


def sandbox(root: Path):
    installed = LocalPaths()
    names = json.loads(installed.names.read_text())
    digest = names["names"][MODEL]
    if not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("Expected a pinned model manifest")
    for directory in ("home", "tmp", "state", "config/depose", "data/depose/local", "cache/depose/models"):
        (root / directory).mkdir(parents=True)
    (root / "config/depose/model-names.json").write_text(json.dumps(
        {"schema": names["schema"], "names": {MODEL: digest}}))
    # Runtime identity includes absolute links. Keep its normal shared usage lease.
    (root / "data/depose/local/runtimes").symlink_to(installed.runtimes)
    subprocess.run(["cp", "-a", "--reflink=auto", installed.models / digest,
                    root / "cache/depose/models"], check=True)
    return dict(PATH=os.environ["PATH"], HOME=str(root / "home"), TMPDIR=str(root / "tmp"),
                XDG_CACHE_HOME=str(root / "cache"), XDG_CONFIG_HOME=str(root / "config"),
                XDG_DATA_HOME=str(root / "data"), XDG_STATE_HOME=str(root / "state"),
                DEPOSE_CONFIG="", ORT_DISABLE_TELEMETRY="1", HF_HUB_OFFLINE="1",
                OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                RAYON_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
                CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0])


def generate(root, env, count, seconds):
    clips = []
    clip = root / "clip.wav"
    for sentence in SENTENCES:
        subprocess.run(["espeak-ng", "-v", "en-us", "-s", "155", "-w", clip, sentence], env=env, check=True)
        with wave.open(str(clip)) as wav:
            params = wav.getparams()
            if not 1 <= wav.getnframes() / wav.getframerate() <= 10:
                raise ValueError("Expected short speech clips")
            pcm = wav.readframes(wav.getnframes())
            if len(pcm) != params.nframes * params.nchannels * params.sampwidth:
                raise ValueError("Truncated speech clip")
            clips.append(pcm)
    rng = random.Random(42)
    records = []
    for i in range(count):
        path = root / f"speech-{i:03}.wav"
        prompts = []
        with wave.open(str(path), "wb") as wav:
            wav.setparams(params)
            while wav.tell() < seconds * params.framerate:
                for index in rng.sample(range(len(clips)), len(clips)):
                    wav.writeframesraw(clips[index])
                    prompts.append(index)
                    if wav.tell() >= seconds * params.framerate:
                        break
            records.append(dict(source=str(path), seconds=wav.tell() / params.framerate, prompts=prompts))
    return records


def run(root, timeout):
    env = sandbox(root)
    records = generate(root, env, FILES, SECONDS)
    (root / "inputs.json").write_text(json.dumps(records))
    selector = env["CUDA_VISIBLE_DEVICES"]

    def observe(query):
        return subprocess.check_output(["nvidia-smi", f"--id={selector}", f"--query-{query}",
                                        "--format=csv,noheader,nounits"], text=True, timeout=5, env=env).strip()

    free = int(observe("gpu=memory.free"))
    if free < 4608 + MARGIN_MIB:
        raise RuntimeError(f"Only {free} MiB free, skipping GPU run")
    command = ["depose", "batch", "--json", "--gpu-memory-margin-mb", str(MARGIN_MIB), "--language", "en",
               "--output-dir", str(root / "out"), *[entry["source"] for entry in records]]
    samples = []
    with (root / "batch.jsonl").open("x") as output, ResourceSampler(interval=1) as monitor:
        start = time.monotonic()
        with subprocess.Popen(command, env=env, cwd=root, stdout=output) as batch:
            try:
                while batch.poll() is None:
                    if time.monotonic() - start > timeout:
                        raise TimeoutError("batch exceeded deadline")
                    for row in observe("compute-apps=pid,used_gpu_memory").splitlines():
                        pid, used = row.split(",")
                        try:
                            status = (Path("/proc") / pid / "status").read_text()
                        except OSError:
                            continue
                        if f"PPid:\t{batch.pid}\n" in status:
                            samples.append([time.monotonic() - start, int(pid), int(used)])
                    try:
                        batch.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        pass
            except BaseException:
                batch.send_signal(signal.SIGINT)
                try:
                    batch.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    batch.kill()
                raise
        wall = time.monotonic() - start
    metrics = dict(wall_seconds=wall, returncode=batch.returncode, free_mib=free,
                   worker_samples=samples, resources=monitor.report())
    (root / "metrics.json").write_text(json.dumps(metrics, indent=2))


def score_text(prompts, text):
    """Require each prompt to be recognizable even when whole-file WER is low."""
    sentences = [units(SENTENCES[index], "en") for index in prompts]
    reference = [word for sentence in sentences for word in sentence]
    hypothesis = units(text, "en")
    operations = align(reference, hypothesis)
    matches = {i for op, i, _ in operations if op == "match"}
    start = 0
    for position, sentence in enumerate(sentences, 1):
        end = start + len(sentence)
        if sum(i in matches for i in range(start, end)) < .7 * len(sentence):
            raise ValueError(f"Missing or garbled speech at prompt {position}")
        start = end
    counts = Counter(op for op, _, _ in operations if op != "match")
    if counts.total() > .05 * len(reference):
        raise ValueError("More than 5% word errors")
    repeats = sum(1 for op, _, j in operations if op == "insertion" and (
        j > 0 and hypothesis[j] == hypothesis[j - 1]
        or j + 1 < len(hypothesis) and hypothesis[j] == hypothesis[j + 1]))
    return dict(reference_words=len(reference), word_errors=counts.total(), edits=dict(counts),
                repeated_insertions=repeats)


def check_result(index, source, row):
    result = row["result"]
    if (row["index"] != index or row["source"] != source["source"]
            or result["status"] != "succeeded" or result["reused"] is not False
            or result["partial"] is not False or result["problems"]
            or result["route"] != ROUTE or result["reported_model"] != MODEL):
        raise ValueError(f"Expected fresh local success for item {index}")
    coverage = result["coverage"]
    if (not math.isclose(result["duration_seconds"], source["seconds"], abs_tol=.001)
            or not coverage["covered"] or coverage["missing"] != [] or any(coverage["counts"].values())
            or not result["text"] or not result["text"].strip()):
        raise ValueError(f"Incomplete speech coverage for item {index}")
    return score_text(source["prompts"], result["text"])


def evidence(bundle, seconds):
    records = []
    directory = Path(bundle["path"])
    _, manifest = inspect_bundle(directory, records=records, manifest_sha256=Sha256.parse(bundle["manifest_sha256"]))
    inference, = (r.data for r in records if r.kind == "inference")
    admission = inference["gpu_admission"]
    stream, = (directory / f.path for f in manifest.files if f.path.endswith(".jsonl"))
    events = read_worker_output(stream)
    plan, = (e["chunks"] for e in events if e["record"] == "request")
    audio, = (e for e in events if e["record"] == "audio")
    loaded, = (e for e in events if e["record"] == "loaded")
    chunks = [e for e in events if e["record"] == "chunk-end"]
    terminal = events[-1]
    if (admission["status"] != "admitted" or loaded["device"] != "cuda"
            or loaded["model_manifest_digest"] != inference["loaded_model_manifest_digest"]
            or not math.isclose(audio["samples"] / audio["sample_rate"], seconds, abs_tol=.001)
            or terminal["record"] != "terminal" or terminal["status"] != "complete"
            or terminal["completed_chunks"] != len(chunks) or not chunks or len(chunks) != len(plan)
            or plan[0]["core_start"] != 0 or not math.isclose(plan[-1]["core_end"], seconds, abs_tol=.001)
            or any(a["core_end"] != b["core_start"] for a, b in zip(plan, plan[1:]))
            or any(e["chunk"] != {"index": i, "id": plan[i]["id"]} or e["status"] != "complete"
                   or e["result_kind"] != "nonempty" for i, e in enumerate(chunks))):
        raise ValueError("Incomplete worker evidence")
    return dict(chunks=len(chunks), model_digest=loaded["model_manifest_digest"],
                revision=inference["model_revision"], engine_version=inference["engine_version"],
                loader_seconds=loaded["load_wall_seconds"], resident_mib=admission.get("resident_mb"),
                resident=admission.get("phase") == "resident",
                inference_seconds=sum(e["inference_wall_seconds"] for e in events if e["record"] == "batch"))


def summarize(root):
    metrics = json.loads((root / "metrics.json").read_text())
    sources = json.loads((root / "inputs.json").read_text())
    rows = [json.loads(line) for line in (root / "batch.jsonl").read_text().splitlines()]
    if (metrics["returncode"] != 0 or len(sources) != FILES or len(rows) != FILES
            or len({s["source"] for s in sources}) != FILES
            or any(not SECONDS <= s["seconds"] <= SECONDS + 10 for s in sources)):
        raise ValueError("Batch failed or recording inventory is incomplete")
    files = []
    for i, (source, row) in enumerate(zip(sources, rows, strict=True), 1):
        scores = check_result(i, source, row)
        worker = evidence(row["result"]["bundle"], source["seconds"])
        files.append(dict(index=i, audio_seconds=source["seconds"], prompts=len(source["prompts"]),
                          timings=row["result"]["timings"], **worker, **scores))
    if len({r["result"]["bundle"]["manifest_sha256"] for r in rows}) != FILES:
        raise ValueError("Duplicate evidence bundle")
    if len({f["model_digest"] for f in files}) != 1 or files[0]["resident"]:
        raise ValueError("Expected one model identity from a fresh batch")
    samples = metrics["worker_samples"]
    if not samples or not any(s[2] > 0 for s in samples):
        raise ValueError("No GPU worker sampled")
    audio = sum(f["audio_seconds"] for f in files)
    wall = metrics["wall_seconds"]
    if not math.isfinite(wall) or wall <= 0:
        raise ValueError("Missing batch timing")
    words = sum(f["reference_words"] for f in files)
    errors = sum(f["word_errors"] for f in files)
    return dict(route=ROUTE, completed=len(files), audio_hours=audio / 3600, wall_seconds=wall,
                prompts=sum(f["prompts"] for f in files), free_mib=metrics["free_mib"],
                realtime_factor=wall / audio, speedup=audio / wall, reference_words=words,
                word_errors=errors, wer=errors / words, chunks=sum(f["chunks"] for f in files),
                repeated_insertions=sum(f["repeated_insertions"] for f in files),
                inferred_loads=sum(not f["resident"] for f in files),
                sampled_workers=len({pid for _, pid, _ in samples}), worker_peak_mib=max(s[2] for s in samples),
                resources=metrics["resources"], files=files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=int, default=600, help="Batch wall limit in seconds")
    args = parser.parse_args()
    if args.timeout <= 0 or any(name != "lo" for _, name in socket.if_nameindex()):
        parser.error("Use unshare --map-current-user --net and a positive timeout")
    os.nice(5)
    root = Path(tempfile.mkdtemp(prefix="sustained-asr-", dir=LocalPaths().cache))
    print(f"Evidence directory {root}", flush=True)
    try:
        run(root, args.timeout)
        report = json.dumps(summarize(root), allow_nan=False, indent=2)
        (root / "report.json").write_text(report + "\n")
        print(report)
    finally:
        # Keep the small run evidence and discard rebuildable inputs.
        if (root / "cache").exists():
            shutil.rmtree(root / "cache")
        for path in root.glob("*.wav"):
            path.unlink()
        (root / "data/depose/local/runtimes").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
