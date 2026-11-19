import json
import shutil
import subprocess
import wave
from dataclasses import replace

import pytest

from ai_transcribe.evidence import read_bytes
from ai_transcribe.acquire import SuppliedProvenance, acquire_local, acquire_url
from ai_transcribe.domain import (ChunkPlan, Classification, EngineLimits, ErrorCode,
                                 EvidenceRecord, IdKind, OpaqueId, Producer, ProviderFailure,
                                 RegionLabel, SchemaError, Selection, Sha256, SpeechMap, SpeechRegion)
from ai_transcribe.evidence import EvidenceWriter, verify_bundle
from ai_transcribe.prepare import prepare_audio
from ai_transcribe.segment import FixedSegmenter, plan_chunks, segment_audio
from support.media_stages import audio_format, FakeTools

PRODUCER = Producer("example-caller", "1")
URL = "https://example.invalid/watch/VIDEO_ID"


def test_compact_clock_diagnostics_reconstruct_frames_without_debug_noise():
    from ai_transcribe.prepare import _decode_reports
    frames = []
    lines = []
    for number in range(10000):
        pts = 32000 + number * 320
        frames.append((number, pts, 16000, 320))
        lines.extend([f"[Parsed_ashowinfo_0 @ fixture] n:{number} pts:{pts} pts_time:0 "
                      "fmt:s16 channels:1 rate:16000 nb_samples:320\n",
                      f"unrelated debug packet {number}\n"])
    lines.extend(["[opus @ fixture] skip 312 / discard 0 samples\n"] * 100)
    raw = "".join(lines).encode()
    clock, samples, reports, data = _decode_reports(raw)
    reconstructed = []
    preceding = 0
    for count, samples_per_frame, correction in data["frame_runs"]:
        for _ in range(count):
            reconstructed.append((len(reconstructed), data["first_pts"] + preceding + correction,
                                  data["sample_rate"], samples_per_frame))
            preceding += samples_per_frame
    assert reconstructed == frames
    assert samples == preceding == 3200000 and clock.offset == 2
    assert len(reports) == 1 and len(data["frame_runs"]) == 1
    assert len(json.dumps(data)) < len(raw) / 1000


@pytest.fixture
def writer(tmp_path):
    with EvidenceWriter(tmp_path / "bundle", job_id=OpaqueId.mint(IdKind.JOB), producer=PRODUCER) as value:
        yield value


def read_record(writer, reference):
    return EvidenceRecord.from_bytes(read_bytes(writer.directory / reference.path))


def test_local_observation_and_supplied_provenance_are_separate(tmp_path, writer):
    source = tmp_path / "sample.webm"
    body = b"whole file including container bytes\x00\xff"
    source.write_bytes(body)
    info = b'{ "format_id" : "251", "title": "Public example" }\n\n'
    tools = FakeTools()
    acquired = acquire_local(source, writer, provenance=SuppliedProvenance(info, "fixture-dlp", "251"), runner=tools)
    assert acquired.facts.content.sha256 == Sha256.of(body)
    assert acquired.facts.content.bytes == len(body)
    assert acquired.facts.codec == "opus"
    assert acquired.source is None
    assert read_bytes(writer.directory / acquired.info_json.path) == info
    evidence = read_record(writer, acquired.record)
    assert evidence.data["provenance"]["assertion"] == "supplier-asserted"
    assert evidence.data["provenance"]["yt_dlp_version"] == "fixture-dlp"
    assert evidence.data["observation"]["probe"]["package"] == "ffprobe"
    assert evidence.data["observation"]["probe_argv"] == tools.argv[-1]
    writer.finish()
    assert verify_bundle(writer.directory) == ()


@pytest.mark.parametrize("native", [True, False])
def test_url_download_keeps_actual_bytes_and_prefers_native_opus(tmp_path, writer, native):
    formats = [audio_format("140", "aac")]
    if native:
        formats.insert(0, audio_format("251", "opus"))
    formats.append(audio_format("251-es", "opus", language="es", original=False))
    tools = FakeTools(formats)
    acquired = acquire_url(URL, writer, work_directory=tmp_path, runner=tools, retain_source=True)
    assert acquired.format_id == ("251" if native else "140")
    assert read_bytes(acquired.path) == tools.download_bytes
    assert read_bytes(writer.directory / acquired.info_json.path) == tools.actual_info
    evidence = read_record(writer, acquired.record)
    assert evidence.data["format_id"] == acquired.format_id
    assert evidence.data["yt_dlp"]["package"] == "yt-dlp"
    assert evidence.data["ffmpeg"]["package"] == "ffmpeg"
    argv = evidence.options["download_argv"]
    assert argv in tools.argv
    assert "-x" not in argv
    assert argv[argv.index("--fixup") + 1] == "never"
    assert "--ignore-config" in argv
    assert not list(tmp_path.glob("acquire-*"))
    writer.finish()
    assert verify_bundle(writer.directory) == ()


def test_local_source_can_be_retained_verbatim(tmp_path, writer):
    source = tmp_path / "sample.odd-extension"
    source.write_bytes(b"original source")
    acquired = acquire_local(source, writer, retain_source=True, runner=FakeTools())
    assert read_bytes(acquired.path) == read_bytes(source)
    assert acquired.source.path.endswith(".bin")
    writer.finish()
    assert verify_bundle(writer.directory) == ()


def test_original_language_marker_without_note_is_honored(tmp_path, writer):
    original = audio_format("140", "aac")
    original["format_note"] = "medium"
    tools = FakeTools([original, audio_format("251-es", "opus", language="es", original=False)])
    assert acquire_url(URL, writer, work_directory=tmp_path, runner=tools, retain_source=True).format_id == "140"


@pytest.mark.parametrize("case", ["dub-only", "video-only", "ambiguous", "changed-format", "missing-source",
                                  "bad-duration", "tool-failure", "invalid-provenance"])
def test_acquisition_refusals_are_typed(tmp_path, writer, case):
    tools = FakeTools()
    source = tmp_path / "source.webm"
    source.write_bytes(b"source")
    if case == "dub-only":
        tools.formats = [audio_format("251", "opus", original=False)]
    elif case == "video-only":
        tools.formats[0]["vcodec"] = "vp9"
    elif case == "ambiguous":
        tools.formats = [audio_format("a", "opus"), audio_format("b", "opus", language="es")]
        for fmt in tools.formats:
            fmt.pop("format_note")
            fmt.pop("language_preference")
    elif case == "changed-format":
        tools.actual_override = {"format_id": "dub"}
    elif case == "missing-source":
        source.unlink()
    elif case == "bad-duration":
        tools.duration = "NaN"
    elif case == "tool-failure":
        tools.failed_tool = "ffprobe"
    with pytest.raises(ProviderFailure) as exc:
        if case in ("dub-only", "video-only", "ambiguous", "changed-format"):
            acquire_url(URL, writer, work_directory=tmp_path, runner=tools, retain_source=True)
        else:
            provenance = SuppliedProvenance(b'{} {}') if case == "invalid-provenance" else None
            acquire_local(source, writer, provenance=provenance, runner=tools)
    assert exc.value.problem.code is ErrorCode.INVALID_REQUEST
    assert exc.value.problem.field
    assert exc.value.problem.recovery


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("retain_pcm", [True, False])
def test_prepare_retained_policy_and_disposable_pcm(tmp_path, writer, native, retain_pcm):
    source = tmp_path / ("source.webm" if native else "source.m4a")
    source.write_bytes(b"original audio")
    tools = FakeTools(codec="opus" if native else "aac", duration=1.25)
    tools.decode_offset = 0.25
    tools.transcode_offset = 2.0
    acquired = acquire_local(source, writer, runner=tools)
    with prepare_audio(acquired, writer, retain_audio=True, work_directory=tmp_path, retain_pcm=retain_pcm, runner=tools) as prepared:
        assert prepared.samples == 20000
        assert prepared.duration == 1.25
        assert prepared.clock.source_time(16000) == (1.25 if native else 3.25)
        with wave.open(str(prepared.path)) as pcm:
            assert (pcm.getnchannels(), pcm.getsampwidth(), pcm.getframerate()) == (1, 2, 16000)
        retained = read_record(writer, prepared.retained_record)
        reference = read_record(writer, prepared.record)
        assert retained.data["derived"] is (not native)
        assert reference.producer.package == "ffmpeg"
        assert reference.options["argv"] in tools.argv
        assert reference.data["input"] == prepared.retained_content.to_dict()
        assert reference.data["output"]["sha256"] == str(Sha256.of(read_bytes(prepared.path)))
        assert reference.data["padding_priming_reports"]
        diagnostics = next(item for item in writer.manifest.files if item.role == "ffmpeg-reference-log")
        clock_evidence = json.loads(read_bytes(writer.directory / diagnostics.path))
        assert clock_evidence["schema"] == "ai-transcribe-ffmpeg-clock/2"
        assert clock_evidence["samples"] == prepared.samples
        assert reference.data["pcm"] == (prepared.pcm.to_dict() if retain_pcm else None)
        if native:
            assert read_bytes(writer.directory / prepared.retained_audio.path) == read_bytes(source)
            assert len([argv for argv in tools.argv if argv[0] == "ffmpeg" and "-i" in argv]) == 1
        else:
            assert retained.data["input"]["sha256"] == str(Sha256.of(read_bytes(source)))
            assert retained.data["output"] == prepared.retained_content.to_dict()
            assert retained.options["argv"] in tools.argv
            assert retained.options["argv"][retained.options["argv"].index("-b:a") + 1] == "64k"
            assert acquired.source is None
        path = prepared.path
        writer.finish()
        assert verify_bundle(writer.directory) == ()
    assert path.exists() is retain_pcm
    assert not list(tmp_path.glob("prepare-*"))


@pytest.mark.parametrize("case", ["no-timestamps", "discontinuous", "bad-wav", "changed-source", "bitrate", "ffmpeg"])
def test_preparation_refusals_are_typed_and_clean_temporary_files(tmp_path, writer, case):
    source = tmp_path / "source.webm"
    source.write_bytes(b"native opus")
    tools = FakeTools(duration=0.25)
    acquired = acquire_local(source, writer, runner=tools)
    tools.no_timestamps = case == "no-timestamps"
    tools.discontinuous = case == "discontinuous"
    tools.bad_wav = case == "bad-wav"
    if case == "ffmpeg":
        tools.failed_tool = "ffmpeg"
    if case == "changed-source":
        source.write_bytes(b"changed audio")
    with pytest.raises(ProviderFailure) as exc:
        prepare_audio(acquired, writer, retain_audio=True, work_directory=tmp_path,
                      opus_kbps=65 if case == "bitrate" else 64, runner=tools)
    assert exc.value.problem.code is ErrorCode.INVALID_REQUEST
    assert exc.value.problem.recovery
    assert not list(tmp_path.glob("prepare-*"))


def test_lower_opus_bitrate_is_recorded(tmp_path, writer):
    source = tmp_path / "source.m4a"
    source.write_bytes(b"aac")
    tools = FakeTools(codec="aac", duration=0.25)
    acquired = acquire_local(source, writer, provenance=SuppliedProvenance(b'{}', format_id="140"), runner=tools)
    with prepare_audio(acquired, writer, retain_audio=True, work_directory=tmp_path, opus_kbps=32, runner=tools) as prepared:
        retained = read_record(writer, prepared.retained_record)
        assert retained.options["opus_kbps"] == 32
        assert retained.data["source_format_id"] == "140"


def test_video_opus_remux_preserves_packets_and_source_clock(tmp_path, writer, command_timeout):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("synthetic media check requires ffmpeg and ffprobe")
    source = tmp_path / "video.webm"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
                    "-f", "lavfi", "-i", "color=size=32x32:rate=5:duration=1",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=1",
                    "-af", "asetpts=PTS+2/TB", "-c:v", "libvpx-vp9", "-c:a", "libopus", str(source)],
                   check=True, capture_output=True, timeout=command_timeout)
    acquired = acquire_local(source, writer)
    def probe(path, *args):
        return json.loads(subprocess.check_output(["ffprobe", "-v", "error", *args, "-of", "json", str(path)],
                                                  timeout=command_timeout))
    with prepare_audio(acquired, writer, retain_audio=True, work_directory=tmp_path) as prepared:
        retained = writer.directory / prepared.retained_audio.path
        streams = probe(retained, "-show_streams")["streams"]
        assert len(streams) == 1 and streams[0]["codec_type"] == "audio"
        assert streams[0]["codec_name"] == "opus"
        def packets(path):
            return [p["data_hash"] for p in probe(path, "-select_streams", "a:0", "-show_packets",
                                                "-show_data_hash", "sha256")["packets"]]
        assert packets(retained) == packets(source)
        assert prepared.clock.offset == pytest.approx(2.0, abs=.002)
        assert acquired.source is None
        evidence = read_record(writer, prepared.retained_record)
        assert evidence.options["policy"] == "opus-remux"
        assert evidence.options["audio_codec"] == "copy"
        assert evidence.data["input"] == acquired.facts.content.to_dict()
        assert evidence.data["output"] == prepared.retained_content.to_dict()
        writer.finish()
    assert verify_bundle(writer.directory) == ()


@pytest.mark.parametrize("codec,extension", [("libopus", "webm"), ("aac", "m4a")])
def test_synthetic_ffmpeg_preparation_preserves_nonzero_clock(tmp_path, writer, command_timeout, codec, extension):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("synthetic media check requires ffmpeg and ffprobe")
    source = tmp_path / f"source.{extension}"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=1",
                    "-af", "asetpts=PTS+2/TB", "-c:a", codec, str(source)],
                   check=True, capture_output=True, timeout=command_timeout)
    acquired = acquire_local(source, writer)
    with prepare_audio(acquired, writer, retain_audio=True, work_directory=tmp_path) as prepared:
        assert 1.97 < prepared.clock.offset < 2.01
        assert 3.0 <= prepared.clock.source_time(prepared.samples) < 3.01
        assert prepared.sample_rate == 16000
        evidence = read_record(writer, prepared.record)
        assert evidence.data["padding_priming_reports"]
        assert evidence.options["argv"][evidence.options["argv"].index("-i") + 1] == str(writer.directory / prepared.retained_audio.path)
        writer.finish()
        assert verify_bundle(writer.directory) == ()


@pytest.fixture
def prepared(tmp_path, writer):
    source = tmp_path / "source.webm"
    source.write_bytes(b"native audio")
    tools = FakeTools(duration=121.25)
    acquired = acquire_local(source, writer, runner=tools)
    with prepare_audio(acquired, writer, retain_audio=True, work_directory=tmp_path, runner=tools) as reference:
        yield reference


def test_fixed_map_and_plan_merge_the_final_short_region(prepared, writer):
    segmentation = segment_audio(prepared, writer)
    regions = segmentation.speech_map.regions
    assert [(region.start, region.end) for region in regions] == [(0, 60), (60, 121.25)]
    assert all(region.classification is Classification.UNCLASSIFIED
               and region.selection is Selection.SELECTED and region.labels == () for region in regions)
    assert sum(round((region.end - region.start) * prepared.sample_rate) for region in regions) == prepared.samples
    planned = plan_chunks(prepared, segmentation, writer, limits=EngineLimits(Producer("example-engine", "1")))
    chunks = planned.worker_request(prepared).chunks
    assert [(chunk.core_start, chunk.core_end, chunk.input_start, chunk.input_end) for chunk in chunks] == [
        (0, 60, 0, 61), (60, 121.25, 59, 121.25)]
    assert planned.plan.parents == ()
    assert planned.plan.clock == prepared.clock
    map_record = read_record(writer, segmentation.record)
    plan_record = read_record(writer, planned.record)
    assert map_record.producer.package == "ai-transcribe.fixed-segmenter"
    assert map_record.options["region_seconds"] == 60
    assert plan_record.options["padding_seconds"] == 1
    assert map_record.id == segmentation.speech_map.id
    assert plan_record.id == planned.plan.id
    assert plan_record.data["plan"]["segmentation_id"] == str(segmentation.speech_map.id)
    assert ChunkPlan.from_bytes(planned.plan.to_bytes()) == planned.plan
    writer.finish()
    assert verify_bundle(writer.directory) == ()


@pytest.mark.parametrize("limit", [EngineLimits(PRODUCER, max_input_seconds=30),
                                  EngineLimits(PRODUCER, max_input_samples=480000),
                                  EngineLimits(PRODUCER, max_input_seconds=40, max_input_samples=480000)])
def test_subdivision_is_deterministic_and_recorded(prepared, writer, limit):
    segmentation = segment_audio(prepared, writer)
    first = plan_chunks(prepared, segmentation, writer, limits=limit)
    second = plan_chunks(prepared, segmentation, writer, limits=limit)
    assert first.plan.chunks == second.plan.chunks
    assert first.plan.parents == second.plan.parents
    assert first.plan.options == second.plan.options
    assert first.plan.id != second.plan.id
    assert first.plan.engine_limits == limit
    assert len(first.plan.parents) == 2
    assert [(chunk.core_start, chunk.core_end) for chunk in first.plan.chunks] == [
        (0, 28), (28, 56), (56, 60), (60, 88), (88, 116), (116, 121.25)]
    for parent in first.plan.parents:
        children = [chunk for chunk in first.plan.chunks if chunk.parent_id == parent.id]
        assert children[0].core_start == parent.core_start
        assert children[-1].core_end == parent.core_end
        assert all(left.core_end == right.core_start for left, right in zip(children, children[1:]))
    request = first.worker_request(prepared)
    assert len(request.chunks) == len(first.plan.chunks)
    assert all(round(chunk.input_end * 16000) - round(chunk.input_start * 16000) <= 480000 for chunk in request.chunks)
    assert not {parent.id for parent in first.plan.parents}.intersection(chunk.id for chunk in request.chunks)
    writer.finish()
    assert verify_bundle(writer.directory) == ()


def test_label_sets_and_unselected_intervals_survive_the_map(prepared, writer):
    class LabelledSegmenter:
        def segment(self, reference):
            regions = (SpeechRegion(OpaqueId.mint(IdKind.RECORD), 0, 60, Classification.NON_SPEECH,
                                    Selection.NOT_SELECTED, "detector classified non-speech"),
                       SpeechRegion(OpaqueId.mint(IdKind.RECORD), 60, reference.duration,
                                    Classification.SPEECH, Selection.SELECTED, "detector classified speech",
                                    (RegionLabel("speech", PRODUCER, 0.8), RegionLabel("music", PRODUCER, 0.9),
                                     RegionLabel("singing", PRODUCER, 0.7))))
            return SpeechMap(OpaqueId.mint(IdKind.SEGMENTATION), reference.duration, PRODUCER,
                             (reference.record,), regions, {"threshold": 0.5})
    segmentation = segment_audio(prepared, writer, segmenter=LabelledSegmenter())
    planned = plan_chunks(prepared, segmentation, writer, limits=EngineLimits(PRODUCER))
    assert len(planned.plan.chunks) == 1
    assert planned.plan.chunks[0].core_start == 60
    labels = read_record(writer, segmentation.record).data["speech_map"]["regions"][1]["labels"]
    assert {label["label"] for label in labels} == {"speech", "music", "singing"}
    assert segmentation.speech_map.regions[0].selection is Selection.NOT_SELECTED
    writer.finish()
    assert verify_bundle(writer.directory) == ()


def test_no_selected_regions_produce_an_empty_plan(prepared, writer):
    class Unselected:
        def segment(self, reference):
            value = FixedSegmenter().segment(reference)
            return replace(value, regions=tuple(replace(region, selection=Selection.NOT_SELECTED,
                                                        selection_reason="detector classified non-speech")
                                                for region in value.regions))
    segmentation = segment_audio(prepared, writer, segmenter=Unselected())
    planned = plan_chunks(prepared, segmentation, writer, limits=EngineLimits(PRODUCER))
    assert planned.plan.chunks == planned.plan.parents == ()
    assert planned.worker_request(prepared).chunks == ()
    writer.finish()
    assert verify_bundle(writer.directory) == ()


def test_last_single_sample_merges_without_dropping_audio(prepared, writer):
    width = (prepared.samples - 1) / prepared.sample_rate
    segmentation = segment_audio(prepared, writer, segmenter=FixedSegmenter(width))
    planned = plan_chunks(prepared, segmentation, writer, limits=EngineLimits(PRODUCER), padding_seconds=0)
    assert len(planned.plan.chunks) == 1
    assert planned.plan.chunks[0].core_start == 0
    assert round(planned.plan.chunks[0].core_end * prepared.sample_rate) == prepared.samples


@pytest.mark.parametrize("case", ["padding", "tiny-limit", "invalid-limits", "corrupt-reference",
                                  "wrong-duration", "missing-reference", "duplicate-region", "subsample-bounds"])
def test_segmentation_and_planning_refusals_are_typed(prepared, writer, case):
    class InvalidSegmenter:
        def segment(self, reference):
            value = FixedSegmenter().segment(reference)
            if case == "wrong-duration":
                return replace(value, duration=60, regions=value.regions[:1])
            if case == "missing-reference":
                return replace(value, references=())
            if case == "duplicate-region":
                return replace(value, regions=tuple(replace(region, id=value.regions[0].id) for region in value.regions))
            if case == "subsample-bounds":
                regions = (replace(value.regions[0], end=60.000001), replace(value.regions[1], start=60.000001))
                return replace(value, regions=regions)
            return value
    with pytest.raises(ProviderFailure) as exc:
        if case == "corrupt-reference":
            prepared.path.write_bytes(b"changed")
        segmentation = segment_audio(prepared, writer, segmenter=InvalidSegmenter())
        limits = None if case == "invalid-limits" else EngineLimits(PRODUCER, max_input_seconds=1 if case == "tiny-limit" else None)
        plan_chunks(prepared, segmentation, writer, limits=limits, padding_seconds=-1 if case == "padding" else 1)
    assert exc.value.problem.code is ErrorCode.INVALID_REQUEST
    assert exc.value.problem.recovery


@pytest.mark.parametrize("seconds", [0, -1, float("nan"), True, 1e308, 0.0000001])
def test_fixed_segmenter_refuses_unusable_region_sizes(prepared, writer, seconds):
    with pytest.raises(ProviderFailure):
        segment_audio(prepared, writer, segmenter=FixedSegmenter(seconds))


def test_plan_wire_refuses_unrecorded_children_and_exceeded_limits(prepared, writer):
    segmentation = segment_audio(prepared, writer)
    plan = plan_chunks(prepared, segmentation, writer, limits=EngineLimits(PRODUCER, max_input_seconds=30)).plan
    bad = plan.to_dict()
    bad["parents"] = []
    with pytest.raises(SchemaError, match="parent"):
        ChunkPlan.from_dict(bad)
    bad = plan.to_dict()
    bad["engine_limits"]["max_input_seconds"] = 10
    with pytest.raises(SchemaError, match="limits"):
        ChunkPlan.from_dict(bad)


def test_fractional_limits_and_padding_preserve_sample_math(prepared, writer):
    segmentation = segment_audio(prepared, writer, segmenter=FixedSegmenter(min_region_seconds=1))
    planned = plan_chunks(prepared, segmentation, writer,
                          limits=EngineLimits(PRODUCER, max_input_seconds=2.0000625), padding_seconds=1 / 3)
    assert planned.plan.options["padding_samples"] == 5333
    for chunk in planned.worker_request(prepared).chunks:
        first = round(chunk.input_start * prepared.sample_rate)
        last = round(chunk.input_end * prepared.sample_rate)
        assert 0 <= first < last <= prepared.samples
        assert last - first <= 32001


def test_worker_request_refuses_invalid_language(prepared, writer):
    segmentation = segment_audio(prepared, writer)
    planned = plan_chunks(prepared, segmentation, writer, limits=EngineLimits(PRODUCER))
    with pytest.raises(ProviderFailure) as exc:
        planned.worker_request(prepared, language="")
    assert exc.value.problem.field == "worker_request"


@pytest.mark.parametrize("duration,expected", [
    (120.0135, [(0, 60), (60, 120.0135)]),
    (121.9999375, [(0, 60), (60, 121.9999375)]),
    (122, [(0, 60), (60, 120), (120, 122)]),
    (60.0135, [(0, 60.0135)]),
    (1.5, [(0, 1.5)]),
    (1 / 16000, [(0, 1 / 16000)]),
])
def test_minimum_region_duration_preserves_every_sample(tmp_path, writer, duration, expected):
    source = tmp_path / "source.webm"
    source.write_bytes(b"native audio")
    tools = FakeTools(duration=duration)
    acquired = acquire_local(source, writer, runner=tools)
    with prepare_audio(acquired, writer, retain_audio=True, work_directory=tmp_path, runner=tools) as reference:
        segmentation = segment_audio(reference, writer)
        assert [(r.start, r.end) for r in segmentation.speech_map.regions] == expected
        options = read_record(writer, segmentation.record).options
        assert options["min_region_seconds"] == 2 and options["min_region_samples"] == 32000
        planned = plan_chunks(reference, segmentation, writer, limits=EngineLimits(PRODUCER))
        assert [(c.core_start, c.core_end) for c in planned.plan.chunks] == expected
        assert sum(round((c.core_end - c.core_start) * reference.sample_rate)
                   for c in planned.plan.chunks) == reference.samples
        assert planned.plan.options["min_region_seconds"] == 2
        writer.finish()
        assert verify_bundle(writer.directory) == ()


def test_capped_plan_reserves_minimum_tail_samples(prepared, writer):
    segmentation = segment_audio(prepared, writer)
    limit = EngineLimits(PRODUCER, max_input_seconds=31.99)
    planned = plan_chunks(prepared, segmentation, writer, limits=limit).plan
    assert all(round((c.core_end - c.core_start) * prepared.sample_rate) >= 32000 for c in planned.chunks)
    assert all(round((c.input_end - c.input_start) * prepared.sample_rate) <= 511840 for c in planned.chunks)
    assert [(c.core_start, c.core_end) for c in planned.chunks[:3]] == [(0, 29.99), (29.99, 58), (58, 60)]
    assert sum(round((c.core_end - c.core_start) * prepared.sample_rate) for c in planned.chunks) == prepared.samples
    writer.finish()
    assert verify_bundle(writer.directory) == ()


@pytest.mark.parametrize("cap", [3, 4.01])
def test_planner_refuses_caps_that_require_subminimum_children(prepared, writer, cap):
    segmentation = segment_audio(prepared, writer)
    with pytest.raises(ProviderFailure) as error:
        plan_chunks(prepared, segmentation, writer, limits=EngineLimits(PRODUCER, max_input_seconds=cap))
    assert error.value.problem.field == "engine_limits"
    assert "minimum" in error.value.problem.message


@pytest.mark.parametrize("seconds", [0, -1, float("nan"), True, 1e308, .0000001])
def test_fixed_segmenter_refuses_unusable_minimum_duration(prepared, writer, seconds):
    with pytest.raises(ProviderFailure):
        segment_audio(prepared, writer, segmenter=FixedSegmenter(min_region_seconds=seconds))


def test_decoder_clock_preserves_runs_and_checks_compensation():
    from ai_transcribe.prepare import _decode_reports

    def frame(number, pts, rate=10, samples=4):
        return f"[Parsed_ashowinfo_0 @ fixture] n:{number} pts:{pts} pts_time:0 rate:{rate} nb_samples:{samples}"

    silence = "[SWR @ fixture] adding 3 audio samples of silence"
    discard = "[SWR @ fixture] discarding 2 audio samples"
    padding = "[opus @ fixture] skip 312 / discard 0 samples"
    lines = [frame(0, -10), frame(1, -6), frame(2, 1), silence, frame(3, 3), discard, frame(4, 8)]

    def decode(lines, **options):
        return _decode_reports("\n".join(lines).encode(), **options)

    clock, samples, reports, evidence = decode(
        [*lines, padding, "Reading option discard", padding, "unrelated packet"], max_gap_seconds=0.3)
    assert (clock.offset, clock.rate, samples) == (-1, 0.1, 21)
    assert [(r["kind"], r["frame"], r["position"], r["samples"]) for r in evidence["corrections"]] == [
        ("gap", 2, 8, 3), ("overlap", 3, 15, 2),
    ]
    assert evidence["frame_runs"] == [[2, 4, 0], [1, 4, 3], [1, 4, 1], [1, 4, 2]]
    assert evidence["gaps_filled"] == {"count": 1, "samples": 3}
    assert evidence["overlaps_trimmed"] == {"count": 1, "samples": 2}
    assert reports == [padding]
    slow = [frame(0, 0, rate=1, samples=1), frame(1, 3, rate=1, samples=1),
            "[SWR @ fixture] adding 2 audio samples of silence"]
    assert decode(slow, max_gap_seconds=2)[1] == 4

    errors = (
        ([], "did not report decoded audio timestamps"),
        ([frame(1, 0)], "requires a continuous sample clock"),
        ([frame(0, 0, rate=0)], "requires a continuous sample clock"),
        ([frame(0, 0, samples=0)], "requires a continuous sample clock"),
        ([frame(0, 0), frame(1, 4, rate=20)], "requires a continuous sample clock"),
        ([frame(0, 0), frame(1, 8)], "beyond the 0.3 s gap and overlap bound"),
        ([line for line in lines if line != silence], "corrections disagree"),
    )
    for malformed, reason in errors:
        with pytest.raises((ProviderFailure, IndexError, ZeroDivisionError)) as refusal:
            decode(malformed, max_gap_seconds=0.3)
        assert type(refusal.value) is ProviderFailure
        assert refusal.value.problem.field == "clock"
        assert reason in refusal.value.problem.message


def test_reference_wave_reader_retains_only_complete_mono_pcm(tmp_path):
    from ai_transcribe.prepare import _wav_samples

    path = tmp_path / "reference.wav"

    def file(*, channels=1, sample_bytes=2, rate=16_000, count=1):
        with wave.open(str(path), "wb") as writer:
            writer.setparams((channels, sample_bytes, rate, count, "NONE", "not compressed"))
            writer.writeframes(bytes(channels * sample_bytes * count))

    file()
    assert _wav_samples(path) == 1
    for options in ({"channels": 2}, {"sample_bytes": 1}, {"rate": 8_000}, {"count": 0}):
        file(**options)
        with pytest.raises(ProviderFailure) as refusal:
            _wav_samples(path)
        assert refusal.value.problem.field == "reference_pcm"
    for options, missing in (({}, 1), ({"channels": 2}, 2), ({"sample_bytes": 3}, 1)):
        file(**options)
        path.write_bytes(path.read_bytes()[:-missing])
        with pytest.raises(ProviderFailure) as truncated:
            _wav_samples(path)
        assert truncated.value.problem.field == "reference_pcm"


def test_partition_reserves_minimum_tail_and_retains_sample_boundaries():
    from ai_transcribe.segment import partition_samples

    for start, end, cap, minimum, expected in (
        (5, 9, 2, 2, [(5, 7), (7, 9)]),
        (5, 12, 4, 2, [(5, 9), (9, 12)]),
        (5, 10, 4, 2, [(5, 8), (8, 10)]),
        (5, 13, 4, 4, [(5, 9), (9, 13)]),
    ):
        assert list(partition_samples(start, end, cap, minimum)) == expected
    for start, end, cap, minimum in ((3, 8, 0, 3), (3, 8, 2, 3), (3, 8, 4, 3)):
        with pytest.raises((ProviderFailure, ZeroDivisionError)) as refusal:
            list(partition_samples(start, end, cap, minimum))
        assert type(refusal.value) is ProviderFailure
        assert refusal.value.problem.field == "engine_limits"


def test_sample_clock_options_and_worker_request_preserve_reference_identity(tmp_path):
    from types import SimpleNamespace
    from ai_transcribe.pipeline.retention import MemorySink
    from ai_transcribe.pipeline.runner import Runner
    from ai_transcribe.segment import FixedSegmenter, plan_chunks_stage, segment_audio_stage
    from ai_transcribe.stage_tools import observe
    from ai_transcribe.domain import Reference, SampleClock

    path = tmp_path / "reference.wav"
    path.write_bytes(b"example reference")
    reference = SimpleNamespace(path=path, content=observe(path), samples=8, sample_rate=4,
                                duration=2, clock=SampleClock(-1, 0.25),
                                record=Reference(f"records/{OpaqueId.mint(IdKind.RECORD)}.json"))
    execution = Runner(MemorySink())
    fixed = FixedSegmenter(region_seconds=1, min_region_seconds=0.25)
    segmentation = execution.run(segment_audio_stage(reference, segmenter=fixed))
    plan = execution.run(plan_chunks_stage(reference, segmentation, limits=EngineLimits(PRODUCER), padding_seconds=0))
    worker = plan.worker_request(reference)
    assert [(c.core_start, c.core_end) for c in worker.chunks] == [(0, 1), (1, 2)]
    assert plan.plan.options["padding_samples"] == 0 and plan.plan.options["min_region_samples"] == 1

    with pytest.raises(ProviderFailure) as language:
        plan.worker_request(reference, language=42)
    assert language.value.problem.field == "worker_request"
    assert len(FixedSegmenter(region_seconds=0.25, min_region_seconds=0.25).segment(reference).regions) == 8
    with pytest.raises(ProviderFailure) as width:
        FixedSegmenter(region_seconds=0.25, min_region_seconds=0.5).segment(reference)
    assert width.value.problem.field == "region_seconds"

    for option in (True, "wrong", float("nan"), -0.25, 1e308):
        with pytest.raises((ProviderFailure, TypeError, ValueError, OverflowError)) as refusal:
            execution.run(plan_chunks_stage(reference, segmentation, limits=EngineLimits(PRODUCER),
                                            padding_seconds=option))
        assert type(refusal.value) is ProviderFailure and refusal.value.problem.field == "padding_seconds"
    with pytest.raises(ProviderFailure) as small:
        FixedSegmenter(region_seconds=1, min_region_seconds=0).segment(reference)
    assert small.value.problem.field == "min_region_seconds"

    other = tmp_path / "other.wav"
    other.write_bytes(b"different reference")
    for changes in ({"content": observe(other), "path": other}, {"samples": 7}, {"sample_rate": 8}):
        conflicting = SimpleNamespace(**{**vars(reference), **changes})
        with pytest.raises(ProviderFailure) as refusal:
            plan.worker_request(conflicting)
        assert refusal.value.problem.field == "reference_pcm"

    class FractionalSegmenter:
        def segment(self, value):
            current = fixed.segment(value)
            first, second = current.regions
            return replace(current, regions=(replace(first, end=0.875), replace(second, start=0.875)))

    with pytest.raises(ProviderFailure) as misaligned:
        execution.run(segment_audio_stage(reference, segmenter=FractionalSegmenter()))
    assert misaligned.value.problem.field == "segmentation"

    path.write_bytes(b"replacement contents")
    with pytest.raises(ProviderFailure) as changed:
        plan.worker_request(reference)
    assert changed.value.problem.field == "reference_pcm"


def test_plan_vocal_track_uses_only_its_bound_retained_segmentation(tmp_path):
    from types import SimpleNamespace
    from ai_transcribe.domain import Artifact, Status
    from ai_transcribe.segment import _plan_vocal_track

    segmentation_id = OpaqueId.mint(IdKind.SEGMENTATION)
    path = f"records/{segmentation_id}.json"
    other_path = f"records/{OpaqueId.mint(IdKind.SEGMENTATION)}.json"
    (tmp_path / "records").mkdir()
    speech_map = SpeechMap(segmentation_id, 1, PRODUCER, (), (
        SpeechRegion(OpaqueId.mint(IdKind.RECORD), 0, 1, Classification.UNCLASSIFIED, Selection.SELECTED, "fixture"),),
        {"vocal_track": {"path": "example"}})
    record = EvidenceRecord(segmentation_id, "segmentation", PRODUCER, {}, Status(), (),
                            {"speech_map": speech_map.to_dict()})

    def read(options, value=record, *, listed=True, wrong_size=False, wrong_digest=False):
        name = options.get("vocal_track_reference", {}).get("path", path)
        payload = value.to_bytes()
        (tmp_path / name).write_bytes(payload)
        artifact = Artifact(name, Sha256.of(b"different" if wrong_digest else payload),
                            len(payload) + int(wrong_size), "segmentation")
        wire = SimpleNamespace(options=options, segmentation_id=segmentation_id)
        writer = SimpleNamespace(directory=tmp_path, manifest=SimpleNamespace(records=(artifact,) if listed else ()))
        return _plan_vocal_track(wire, writer)

    fresh = {"vocal_track_reference": {"path": path}}
    assert read(fresh) == read({"vocal_track": True}) == {"path": "example"}
    assert read({}) is None
    for options, value, faults in (
        (fresh, record, {"listed": False}),
        ({"vocal_track_reference": {"path": other_path}}, record, {}),
        (fresh, record, {"wrong_size": True}),
        (fresh, record, {"wrong_digest": True}),
        (fresh, replace(record, kind="other"), {}),
        (fresh, replace(record, data={"speech_map": replace(
            speech_map, id=OpaqueId.mint(IdKind.SEGMENTATION)).to_dict()}), {}),
    ):
        with pytest.raises((ProviderFailure, AttributeError)) as refusal:
            read(options, value, **faults)
        assert type(refusal.value) is ProviderFailure and refusal.value.problem.field == "segmentation"


def test_preparation_retains_exact_audio_renditions_and_removes_only_scratch(tmp_path):
    from pathlib import Path
    from ai_transcribe.prepare import prepare_audio

    for name, codec, video, source_saved, keep_audio, keep_pcm, bitrate in (
        ("native", "opus", False, False, True, True, 1),
        ("already-retained", "opus", False, True, True, False, 64),
        ("temporary", "opus", False, False, False, False, 64),
        ("remux", "opus", True, False, True, False, 64),
        ("transcode", "aac", False, False, True, False, 64),
    ):
        directory = tmp_path / name
        directory.mkdir()
        source = directory / "source.webm"
        body = b"source audio"
        source.write_bytes(body)
        tools = FakeTools(codec=codec, duration=.025)
        tools.transcode_offset = 2.0
        tools.decode_offset = .25

        def command(argv):
            result = tools(argv)
            if video and argv[0] == "ffprobe" and argv[-1] == str(source):
                probe = json.loads(result.stdout)
                probe["streams"].append({"index": 1, "codec_type": "video", "codec_name": "vp9"})
                return subprocess.CompletedProcess(argv, result.returncode, json.dumps(probe).encode(), result.stderr)
            return result

        with EvidenceWriter(directory / "bundle", job_id=OpaqueId.mint(IdKind.JOB), producer=PRODUCER) as writer:
            acquired = acquire_local(source, writer, runner=command, retain_source=source_saved)
            try:
                prepared = prepare_audio(acquired, writer, work_directory=directory, runner=command,
                                         retain_pcm=keep_pcm, retain_audio=keep_audio, opus_kbps=bitrate)
            except (ProviderFailure, AttributeError, TypeError, FileNotFoundError) as error:
                pytest.fail(f"Observed input could not prepare its valid rendition: {error}")

            with prepared:
                policy = "opus-remux" if video else "native-opus" if codec == "opus" else "opus-transcode"
                retained = read_record(writer, prepared.retained_record)
                reference = read_record(writer, prepared.record)
                assert retained.options["policy"] == policy
                assert prepared.samples == 400 and prepared.sample_rate == 16000
                inputs = [argv for argv in tools.argv if argv[0] == "ffmpeg" and "-i" in argv]
                assert len(inputs) == (1 if policy == "native-opus" else 2)
                assert inputs[-1][-7:-1] == ["-c:a", "pcm_s16le", "-ar", "16000", "-ac", "1"]
                assert prepared.path.is_file()
                assert (prepared.pcm is not None) is keep_pcm
                if keep_pcm:
                    assert prepared.path == writer.directory / prepared.pcm.path
                    assert not list(directory.glob("prepare-*"))
                assert prepared.clock.offset == (2.25 if policy == "opus-transcode" else .25)
                assert (prepared.retained_audio is not None) is (keep_audio or source_saved)
                if source_saved:
                    assert prepared.retained_audio == acquired.source
                    assert not any(f.role == "retained-audio" for f in writer.manifest.files)
                if keep_audio and not source_saved:
                    saved = writer.directory / prepared.retained_audio.path
                    assert saved.read_bytes() == (body if policy == "native-opus" else b"derived opus audio")
                    if policy != "native-opus":
                        assert not Path(inputs[0][-1]).exists()
                        assert Path(inputs[-1][inputs[-1].index("-i") + 1]) == saved
                assert reference.data["input"] == prepared.retained_content.to_dict()
                assert reference.data["output"] == prepared.content.to_dict()
                writer.finish()
                assert verify_bundle(writer.directory) == ()
            assert not list(directory.glob("prepare-*"))

    from ai_transcribe.acquire import acquire_local_stage
    from ai_transcribe.pipeline.effects import File
    from ai_transcribe.pipeline.retention import MemorySink
    from ai_transcribe.pipeline.runner import Runner
    from ai_transcribe.prepare import prepare_audio_stage

    class ObservedSink(MemorySink):
        def retain(self, effect):
            if isinstance(effect, File):
                roles.append(effect.role)
            return super().retain(effect)

    roles = []
    execution = Runner(ObservedSink())
    source = tmp_path / "already-retained" / "source.webm"
    tools = FakeTools(duration=.025)
    acquired = execution.run(acquire_local_stage(source, retain_source=True, runner=tools))
    output = execution.run(prepare_audio_stage(acquired, work_directory=tmp_path, runner=tools,
                                               retain_audio=True, retain_pcm=True))
    with output:
        assert output.path.is_file() and output.retained_audio == acquired.source
        assert roles == ["acquired-media", "reference-pcm"]
    assert not output.path.exists()


def test_preparation_rejects_independent_digest_clock_stream_and_bitrate_failures(tmp_path, monkeypatch):
    from pathlib import Path
    from ai_transcribe.prepare import prepare_audio

    for case, field, reason in (
        ("before", "source", "differs before preparation"),
        ("acquired", "source", "changed during preparation"),
        ("retained", "source", "changed during preparation"),
        ("tally", "clock", "reference WAV samples disagree"),
        ("rate", "clock", "reference WAV samples disagree"),
        ("remux-codec", "retained_audio", "remux audio-only Opus"),
        ("remux-stream", "retained_audio", "remux audio-only Opus"),
        ("transcode-codec", "retained_audio", "produce audio-only Opus"),
        ("transcode-stream", "retained_audio", "produce audio-only Opus"),
        ("boolean", "opus_kbps", "from 1 to 64"),
        ("zero", "opus_kbps", "from 1 to 64"),
        ("fraction", "opus_kbps", "from 1 to 64"),
        ("outside-bitrate", "opus_kbps", "from 1 to 64"),
        ("decode-io", "prepare", "writable work directory"),
    ):
        directory = tmp_path / case
        directory.mkdir()
        source = directory / "source.webm"
        source.write_bytes(b"original")
        codec = "aac" if case.startswith("transcode") or case in {"acquired", "retained"} else "opus"
        tools = FakeTools(codec=codec, duration=.025)

        def command(argv):
            path = Path(argv[-1])
            pcm = argv[0] == "ffmpeg" and path.suffix == ".wav"
            result = tools(argv)
            stdout, stderr = result.stdout, result.stderr
            if pcm:
                if case == "tally":
                    stderr = stderr.replace(b"nb_samples:400", b"nb_samples:401")
                elif case == "rate":
                    stderr = stderr.replace(b"rate:16000", b"rate:8000")
                elif case == "acquired":
                    source.write_bytes(b"changed original")
                elif case == "retained":
                    Path(argv[argv.index("-i") + 1]).write_bytes(b"changed rendition")
            if argv[0] == "ffprobe" and "-show_streams" in argv and case.startswith(("remux-", "transcode-")):
                probe = json.loads(stdout)
                if path == source and case.startswith("remux-") or path != source and case.endswith("-stream"):
                    probe["streams"].append({"index": 1, "codec_type": "video", "codec_name": "vp9"})
                if path != source and case.endswith("-codec"):
                    probe["streams"][0]["codec_name"] = "aac"
                stdout = json.dumps(probe).encode()
            return subprocess.CompletedProcess(argv, result.returncode, stdout, stderr)

        with EvidenceWriter(directory / "bundle", job_id=OpaqueId.mint(IdKind.JOB), producer=PRODUCER) as writer:
            acquired = acquire_local(source, writer, runner=command)
            if case == "before":
                source.write_bytes(b"changed early")
            bitrate = {"boolean": True, "zero": 0, "fraction": 24.5, "outside-bitrate": 65}.get(case, 64)
            with monkeypatch.context() as patch, pytest.raises((ProviderFailure, TypeError, AttributeError)) as refusal:
                if case == "decode-io":
                    def broken_wav(path):
                        raise OSError("reading fixture WAV failed")
                    patch.setattr("ai_transcribe.prepare._wav_samples", broken_wav)
                prepare_audio(acquired, writer, work_directory=directory, runner=command, opus_kbps=bitrate)
            error = refusal.value
            assert type(error) is ProviderFailure
            assert error.problem.code is ErrorCode.INVALID_REQUEST and error.problem.field == field
            assert reason in error.problem.message
            assert not list(directory.glob("prepare-*"))


def test_decoder_default_clock_bounds_keep_exact_gap_and_jitter_contract():
    from ai_transcribe.prepare import _decode_reports, clock_tolerance

    assert clock_tolerance({"time_base": "1/1000"}, 16000) == 320
    assert clock_tolerance({"time_base": "1/10"}, 16000) == 1600

    def decode(gap):
        lines = ["[Parsed_ashowinfo_0 @ fixture] n:0 pts:0 pts_time:0 rate:1 nb_samples:1",
                 f"[Parsed_ashowinfo_0 @ fixture] n:1 pts:{gap + 1} pts_time:0 rate:1 nb_samples:1",
                 f"[SWR @ fixture] adding {gap} audio samples of silence"]
        return _decode_reports("\n".join(lines).encode())

    try:
        clock, size, _, retained = decode(10)
    except (ProviderFailure, IndexError, AttributeError, UnboundLocalError) as error:
        pytest.fail(f"A qualified timestamp correction did not retain source samples: {error}")
    assert (clock.offset, clock.rate, size) == (0, 1, 12)
    assert retained["max_gap_samples"] == 10 and retained["frame_runs"] == [[1, 1, 0], [1, 1, 10]]
    with pytest.raises(ProviderFailure) as refusal:
        decode(11)
    assert refusal.value.problem.field == "clock" and "beyond the 10 s" in refusal.value.problem.message


def test_prepared_media_replay_binds_recorded_sources_renditions_and_clock(tmp_path):
    from pathlib import Path
    from ai_transcribe.custody import prepared_input, reference_audio
    from ai_transcribe.everyday import _records

    source = tmp_path / "source.m4a"
    source.write_bytes(b"original audio")
    tools = FakeTools(codec="aac", duration=.025)
    tools.transcode_offset = 2.0
    tools.decode_offset = .25
    bundle = tmp_path / "bundle"
    with EvidenceWriter(bundle, job_id=OpaqueId.mint(IdKind.JOB), producer=PRODUCER) as writer:
        acquired = acquire_local(source, writer, runner=tools)
        with prepare_audio(acquired, writer, work_directory=tmp_path, runner=tools) as prepared:
            pcm = prepared.path.read_bytes()
        writer.finish()
    manifest, stored = _records(bundle)
    acquisition = next(r for r in stored if r.kind == "acquisition")
    rendition = next(r for r in stored if r.kind == "retained-audio")
    preparation = next(r for r in stored if r.kind == "preparation")
    other_acquisition = replace(acquisition, id=OpaqueId.mint(IdKind.ACQUISITION),
                                options={**acquisition.options, "local_path": str(tmp_path / "absent")})
    other_rendition = replace(rendition, id=OpaqueId.mint(IdKind.RECORD), options={**rendition.options, "policy": "native-opus"})
    records = (other_acquisition, other_rendition, *stored)
    safe = {"custody": {}, "custody_evidence": []}

    def work(label):
        path = tmp_path / label
        path.mkdir()
        return path

    def check(label, stage=prepared_input, *, runner=tools, retained=records, basis=preparation):
        return stage(bundle, manifest, retained, basis, work(label), runner=runner, **safe)

    try:
        reproduced = check("rendition")
    except ProviderFailure as error:
        pytest.fail(f"Replay chose a record that does not belong to the preparation: {error}")
    assert reproduced.read_bytes() == b"derived opus audio"
    assert check("reference", reference_audio).read_bytes() == pcm
    assert tools.argv[-1][-7:-1] == ["-c:a", "pcm_s16le", "-ar", "16000", "-ac", "1"]

    def reject(label, field, message, **options):
        with pytest.raises((ProviderFailure, AttributeError, TypeError)) as failure:
            check(label, **options)
        error = failure.value
        assert type(error) is ProviderFailure and error.problem.field == field
        assert message in error.problem.message
        return error.problem.message

    for missing in ("acquisition", "retained-audio"):
        reject(missing, "source", "no acquired source identity",
               retained=tuple(r for r in records if r.kind != missing))

    def change_source(argv):
        result = tools(argv)
        if Path(argv[-1]).suffix == ".opus":
            source.write_bytes(b"changed during rendition")
        return result

    reject("interrupted-rendition", "source", "changed during preparation", runner=change_source)
    source.write_bytes(b"original audio")

    def bad_rendition(argv):
        result = tools(argv)
        if Path(argv[-1]).suffix == ".opus":
            Path(argv[-1]).write_bytes(b"different rendition")
        return result

    message = reject("wrong-output", "source", "Prepared media differs", runner=bad_rendition)
    assert json.loads(message.split(": ", 1)[1]) == {"identity": preparation.data["input"],
                                                    "encoder": rendition.producer.to_dict()}

    def change_pcm_input(argv):
        result = tools(argv)
        if Path(argv[-1]).suffix == ".wav":
            Path(argv[argv.index("-i") + 1]).write_bytes(b"changed while decoding")
        return result

    reject("interrupted-reference", "source", "changed during decoding", stage=reference_audio, runner=change_pcm_input)
    for label, field, wrong in (
        ("clock-rate", "clock", {**preparation.data["clock"], "offset": 0}),
        ("clock-count", "samples", preparation.data["samples"] + 1),
    ):
        reject(label, "clock", "does not reproduce the recorded source clock", stage=reference_audio,
               basis=replace(preparation, data={**preparation.data, field: wrong}))


def test_reference_replay_distinguishes_cached_pcm_role_digest_and_sample_count(tmp_path):
    from io import BytesIO
    from ai_transcribe.custody import reference_audio
    from ai_transcribe.domain import Status

    def wav(body):
        stream = BytesIO()
        with wave.open(stream, "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(16000)
            output.writeframes(body)
        return stream.getvalue()

    good, changed, shorter = wav(b"\x01\x00" * 8), wav(b"\x02\x00" * 8), wav(b"\x01\x00" * 4)
    expected = {"sha256": str(Sha256.of(good)), "bytes": len(good)}
    directory = tmp_path / "media"
    with EvidenceWriter(directory, job_id=OpaqueId.mint(IdKind.JOB), producer=PRODUCER) as writer:
        other = writer.add_bytes(changed, extension="wav", role="reference-pcm")
        short = writer.add_bytes(shorter, extension="wav", role="reference-pcm")
        unqualified = writer.add_bytes(good, extension="bin", role="untyped-media")
        retained = writer.add_bytes(good, extension="wav", role="reference-pcm")
        manifest = writer.finish()
    preparation = EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "preparation", PRODUCER, {}, Status(), (),
                                 {"output": expected, "input": expected, "samples": 8, "pcm": None})

    def reuse(label, *, explicit=None, inventory=manifest, edits=None):
        work = tmp_path / label
        work.mkdir()
        basis = replace(preparation, data={**preparation.data, "pcm": explicit, **(edits or {})})
        try:
            return reference_audio(directory, inventory, (), basis, work, custody={}, custody_evidence=[])
        except KeyError as error:
            pytest.fail(f"The retained reference was bypassed: {error}")

    assert reuse("matching-cache").read_bytes() == good
    without_pcm = replace(manifest, files=tuple(a for a in manifest.files if a.role != "reference-pcm"))
    assert reuse("explicit-reference", explicit=unqualified.to_dict(), inventory=without_pcm).read_bytes() == good

    for label, options in (
        ("wrong-digest", {"explicit": other.to_dict()}),
        ("wrong-size", {"explicit": short.to_dict()}),
        ("wrong-count", {"explicit": retained.to_dict(), "edits": {"samples": 7}}),
    ):
        with pytest.raises(ProviderFailure) as refusal:
            reuse(label, **options)
        assert refusal.value.problem.field == "reference_pcm"
        assert "exact recorded digest and sample count" in refusal.value.problem.message
    for label, inventory, output in (
        ("unqualified-role", without_pcm, expected),
        ("unqualified-size", manifest, {**expected, "bytes": len(good) + 1}),
    ):
        with pytest.raises(ProviderFailure) as refusal:
            reuse(label, inventory=inventory, edits={"output": output, "input": {"sha256": "0" * 64, "bytes": 1}})
        assert refusal.value.problem.field == "source"
        assert "no acquired source identity" in refusal.value.problem.message


def test_prepared_replay_qualifies_both_digest_and_size_of_retained_input(tmp_path):
    from ai_transcribe.custody import prepared_input
    from ai_transcribe.domain import Status

    body = b"exact retained rendition"
    digest = Sha256.of(body)
    earlier = later = None
    for number in range(256):
        other = bytes([number]) * len(body)
        if str(Sha256.of(other)) < str(digest):
            earlier = other
        elif str(Sha256.of(other)) > str(digest):
            later = other
        if earlier and later:
            break
    assert earlier and later
    directory = tmp_path / "media"
    with EvidenceWriter(directory, job_id=OpaqueId.mint(IdKind.JOB), producer=PRODUCER) as writer:
        writer.add_bytes(earlier, extension="bin", role="other")
        writer.add_bytes(later, extension="bin", role="other")
        writer.add_bytes(body, extension="opus", role="retained-audio")
        manifest = writer.finish()
    identity = {"sha256": str(digest), "bytes": len(body)}
    preparation = EvidenceRecord(OpaqueId.mint(IdKind.RECORD), "preparation", PRODUCER, {}, Status(), (),
                                 {"input": identity})

    def lookup(label, basis):
        work = tmp_path / label
        work.mkdir()
        return prepared_input(directory, manifest, (), basis, work, custody={}, custody_evidence=[])

    try:
        reproduced = lookup("qualified", preparation)
    except ProviderFailure as error:
        pytest.fail(f"The exact retained rendition was rejected: {error}")
    assert reproduced.suffix == ".opus" and reproduced.read_bytes() == body
    for length in (len(body) - 1, len(body) + 1):
        altered = replace(preparation, data={"input": {**identity, "bytes": length}})
        with pytest.raises(ProviderFailure) as refusal:
            lookup(str(length), altered)
        assert refusal.value.problem.field == "source"
        assert "no acquired source identity" in refusal.value.problem.message


def test_media_tool_outcomes_require_success_status_and_captured_byte_streams():
    from subprocess import CompletedProcess

    from ai_transcribe.domain import ErrorCode, ProviderFailure
    from ai_transcribe.stage_tools import run

    command = ["example-tool", "--examine"]
    success = CompletedProcess(command, 0, b"synthetic output", b"")
    assert run(lambda argv: success, command) is success

    for supplied, detail in (
        (CompletedProcess(command, 3, b"", b"  ERROR: example failure\nsummary ignored\n"), ": ERROR: example failure"),
        (CompletedProcess(command, 0, "text stdout", b""), ""),
        (CompletedProcess(command, 0, b"", "text stderr"), ""),
    ):
        with pytest.raises(ProviderFailure) as rejected:
            run(lambda argv: supplied, command)
        assert rejected.value.problem.code is ErrorCode.INVALID_REQUEST
        assert rejected.value.problem.field == "tools"
        assert rejected.value.problem.message == "example-tool could not complete the media operation" + detail


def test_media_observation_binds_regular_bytes_and_both_file_identities(tmp_path, monkeypatch):
    import os
    from types import SimpleNamespace

    from ai_transcribe import stage_tools
    from ai_transcribe.domain import ErrorCode, ProviderFailure, Sha256

    path = tmp_path / "media.bin"
    data = b"synthetic source bytes"
    path.write_bytes(data)
    current = stage_tools.observe(path)
    assert current.to_dict() == {"sha256": str(Sha256.of(data)), "bytes": len(data)}

    def reject(candidate):
        with pytest.raises(ProviderFailure) as caught:
            stage_tools.observe(candidate)
        assert caught.value.problem.code is ErrorCode.INVALID_REQUEST
        assert caught.value.problem.field == "source"
        assert caught.value.problem.message == "Media must be an unchanged regular file"

    fifo = tmp_path / "synthetic.pipe"
    os.mkfifo(fifo)
    reject(fifo)
    reject(tmp_path / "absent")
    alias = tmp_path / "alias.bin"
    alias.symlink_to(path.name)
    reject(alias)

    fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns", "st_mode")

    def changed(stamp, **updates):
        return SimpleNamespace(**{**{field: getattr(stamp, field) for field in fields}, **updates})

    class ReportedPath(type(path)):
        def stat(self, **kwargs):
            actual = super().stat(**kwargs)
            return changed(actual, st_size=actual.st_size + 1)

    for mismatch in ("descriptor-changed", "read-length", "named-file-replaced"):
        calls = []
        replacement = tmp_path / "replacement.bin"
        if mismatch == "named-file-replaced":
            replacement.write_bytes(data)

        def fstat(fd):
            actual = os.fstat(fd)
            calls.append(fd)
            if mismatch == "descriptor-changed" and len(calls) == 1:
                return changed(actual, st_ctime_ns=actual.st_ctime_ns - 1)
            if mismatch == "read-length":
                return changed(actual, st_size=actual.st_size + 1)
            if mismatch == "named-file-replaced" and len(calls) == 2:
                replacement.replace(path)
            return actual

        fake_os = SimpleNamespace(**{**vars(os), "fstat": fstat})
        with monkeypatch.context() as patch:
            patch.setattr(stage_tools, "os", fake_os)
            reject(ReportedPath(path) if mismatch == "read-length" else path)
        assert len(calls) == 2 and path.read_bytes() == data


def test_media_metadata_refuses_nonobjects_duplicate_keys_and_nonfinite_values():
    from ai_transcribe.domain import ErrorCode, ProviderFailure
    from ai_transcribe.stage_tools import json_object

    assert json_object(b'{"duration":0,"optional":null}', "info_json") == {"duration": 0, "optional": None}
    for body in (b"[]", b"1", b"null", b"true", b'{"a":1,"a":2}', b'{"x":NaN}', b'{"x":1e400}', b"\xff"):
        with pytest.raises(ProviderFailure, match="JSON object with unique keys and finite numbers") as error:
            json_object(body, "info_json")
        assert error.value.problem.code is ErrorCode.INVALID_REQUEST
        assert error.value.problem.field == "info_json"


def test_tool_diagnostics_and_imports_keep_typed_refusals_and_exact_identity(tmp_path):
    import subprocess
    from dataclasses import replace
    from types import SimpleNamespace

    from ai_transcribe.domain import ErrorCode, ProviderFailure, Sha256
    from ai_transcribe.stage_tools import _reason, identity, import_file, observe, published
    from support.evidence import writer

    try:
        assert _reason(ValueError("description")) == ""
        nonbytes = _reason(SimpleNamespace(stderr="not a captured byte stream"))
    except (AttributeError, TypeError) as error:
        pytest.fail(f"Uncaptured tool stderr changed the typed failure: {error}")
    assert nonbytes == ""
    error = subprocess.CalledProcessError(2, ["synthetic"], stderr=b"start\nERROR: precise cause\ntrailing details\n")
    assert _reason(error) == ": ERROR: precise cause"
    assert _reason(subprocess.CalledProcessError(2, ["synthetic"], stderr=b"\n\t")) == ""

    def undocumented(argv):
        return subprocess.CompletedProcess(argv, 0, stdout=b" \t\n", stderr=b"")

    with pytest.raises(ProviderFailure) as absent:
        identity(undocumented, "example")
    assert absent.value.problem.field == "tools" and "did not report its identity" in absent.value.problem.message
    with pytest.raises(ProviderFailure) as refused:
        published(None, "example-evidence")
    assert refused.value.problem.code is ErrorCode.STORAGE_FAILURE
    assert refused.value.problem.field == "example-evidence"

    source = tmp_path / "native.bin"
    source.write_bytes(b"expected exact bytes")
    expected = observe(source)
    with writer(tmp_path / "bundle") as output:
        ref = import_file(output, source, expected, extension="bin", role="fixture")
        assert (output.directory / ref.path).read_bytes() == source.read_bytes()
        for invalid in (replace(expected, bytes=expected.bytes + 1), replace(expected, sha256=Sha256.of(b"wrong"))):
            with pytest.raises(ProviderFailure) as refusal:
                import_file(output, source, invalid, extension="bin", role="fixture")
            assert refusal.value.problem.code is ErrorCode.INVALID_REQUEST
            assert refusal.value.problem.field == "source"


def test_local_reading_reports_the_observed_language_without_echoing_the_hint(tmp_path):
    from ai_transcribe.adapters.local import local_adapter
    from ai_transcribe.domain import json_bytes

    output = tmp_path / "worker.jsonl"

    def read(annotations):
        rows = [{"record": "request", "language": "en"}, *annotations,
                {"record": "segment", "chunk": {"id": "a"}, "native": {"text": "Olá."}}]
        output.write_bytes(b"".join(json_bytes({"schema": "ai-transcribe-worker-output/1", **row}) for row in rows))
        return local_adapter("faster-whisper").read("local:faster-whisper:cpu:large-v3", output)

    annotation = {"record": "chunk-info", "chunk": {"id": "a"}, "native": {"language": "pt"}}
    observed = read([annotation])
    assert observed.language == "pt" and observed.evidence["requested_language"] == "en"
    assert read([]).language is None
    assert read([annotation, {"record": "alignment", "chunk": {"id": "b"}, "language": "es"}]).language is None
