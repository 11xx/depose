

from support.region_pass import register
from support.regions import region_map_stage


class Adapter:
    def __init__(self, cells, failure=None):
        self.cells, self.failure, self.calls = cells, failure, []

    def observe(self, reference, executable, *, work_directory, options):
        self.calls.append(reference.content.sha256)
        if self.failure:
            raise self.failure
        track_path = work_directory / "fixture-vocal.track"
        result = yield from region_map_stage(reference, self.cells, keep_track=True, track_path=track_path)
        return result, track_path


def registered(paths, tmp_path):
    from types import SimpleNamespace
    register(SimpleNamespace(paths=paths), tmp_path)
