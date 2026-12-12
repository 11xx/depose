import io
import json

import pytest

from depose import batch, cli, settings
from depose.domain import json_bytes
from depose.local.families import FAST_ROUTE
from depose.result import Result


def frame(index, request):
    return json_bytes({"schema": "depose-batch-request/1", "id": index, "request": request})


def test_stream_flushes_per_source_and_reuses_one_worker(monkeypatch):
    closed, seen = [], []
    writer = io.BytesIO()
    first = Result("run", "succeeded", route=FAST_ROUTE, text="A\nB")
    calls = [{"source": {"location": "one.ogg"}, "output": {"bundle_dir": "/one"}},
             {"source": {"location": "-"}}, {"source": {"location": "https://example.invalid/"}},
             {"source": {"location": "x"}, "routing": {"cloud": True}},
             {"source": {"location": "x"}, "output": {"retention": "none"}},
             {"source": {"location": "two.ogg"}, "output": {"bundle_dir": "/two"}}]

    class Reader(io.BytesIO):
        index = 0

        def readline(self, size):
            assert len(writer.getvalue().splitlines()) == self.index
            self.index += 1
            return super().readline(size)

    def execute(request, worker, **kwargs):
        assert request["routing.model"] == FAST_ROUTE and request["routing.offline"]
        assert request["output.retention"] == "evidence"
        seen.append((worker, request["output.bundle_dir"]))
        return first

    monkeypatch.setattr(batch.WarmWorker, "close", lambda self: closed.append(self))
    monkeypatch.setattr(batch.engine, "execute", execute)
    monkeypatch.setattr(batch.engine, "result", lambda op, value: value)
    reader = Reader(b"".join(frame(i, req) for i, req in enumerate(calls, 1)))
    assert batch.stream(settings.read(), reader, writer) == 0
    rows = list(map(json.loads, writer.getvalue().splitlines()))
    assert [r["id"] for r in rows] == list(range(1, 7))
    assert [r["exit_code"] for r in rows] == [0, 2, 2, 2, 2, 0]
    assert rows[-1]["schema"] == "depose-batch-result/1" and rows[-1]["result"] == first.to_dict()
    assert seen == [(closed[0], "/one"), (closed[0], "/two")] and len(closed) == 1


@pytest.mark.parametrize("bad", [b"{", b"{}\n", frame(2, {}), frame(True, {}), frame(1, {})[:-1],
    frame(1, {}).replace(b'"id":1', b'"id":9,"id":1'), b"\xff\n",
    frame(1, {"x": 0}).replace(b'"x":0', b'"x":NaN'), frame(1, {"x": "a"}).replace(b'"a"', b'"\\ud800"')])
def test_broken_framing_stops_before_dispatch(bad):
    output = io.BytesIO()
    assert batch.stream(settings.read(), io.BytesIO(bad + frame(2, {})), output) == 2
    assert not output.getvalue()


def test_hold_batch_pins_root_and_treats_subjects_as_identities(monkeypatch, capsys, tmp_path):
    from depose import mediahold
    uuid = "00000000-0000-0000-0000-000000000001"
    monkeypatch.setattr(mediahold, "read_archive", lambda _: (tmp_path, {"archive_id": uuid}))
    seen = []

    def execute(request, **kwargs):
        seen.append((request["source.hold"], request["source.location"]))
        return Result("run", "succeeded")

    monkeypatch.setattr(batch.engine, "execute", execute)
    monkeypatch.setattr(batch.engine, "result", lambda op, value: value)
    args = ["youtube/videos/example0001", "invalid", "youtube/videos/example0002"]
    assert cli.main(["batch", "--hold", str(tmp_path), "--json", *args]) == 1
    assert [json.loads(line)["result"]["status"] for line in capsys.readouterr().out.splitlines()] == [
        "succeeded", "refused", "succeeded"]
    assert seen == [((str(tmp_path), name, uuid), None) for name in args[::2]]


def test_held_batch_refuses_output_into_archive(tmp_path):
    document = {"source": {"hold": {"root": str(tmp_path), "subject": "local/recordings/one"}},
                "output": {"dir": str(tmp_path / "exports")}}
    output = io.BytesIO()
    assert batch.stream(settings.read(), io.BytesIO(frame(1, document)), output) == 0
    result = json.loads(output.getvalue())
    assert result["exit_code"] == 2 and "outside" in result["result"]["problems"][0]["message"]
    assert not list(tmp_path.iterdir())
