

from support.region_pass import register
from support.regions import region_map


class Adapter:
    def __init__(self, cells, failure=None):
        self.cells, self.failure, self.calls = cells, failure, []

    def classify(self, reference, executable, *, work_directory, options, writer):
        self.calls.append(reference.content.sha256)
        if self.failure:
            raise self.failure
        return region_map(reference, self.cells, writer=writer)


def registered(paths, tmp_path):
    from types import SimpleNamespace
    register(SimpleNamespace(paths=paths), tmp_path)
