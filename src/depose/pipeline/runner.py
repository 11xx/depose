"""Drive value-returning stages and deliver checkpoint failures to their caller."""
from .effects import Dispatch, Observations, Record


class Runner:
    def __init__(self, sink, observations=None):
        self.sink = sink
        self.observations = observations if observations is not None else Observations()

    def run(self, stage):
        try:
            effect = next(stage)
            while True:
                try:
                    value = self.apply(effect)
                except BaseException as exc:
                    effect = stage.throw(exc)
                else:
                    effect = stage.send(value)
        except StopIteration as finished:
            return finished.value
        finally:
            stage.close()

    def apply(self, effect):
        if isinstance(effect, Dispatch):
            return self.sink.dispatch(effect, lambda attempt: self.run(effect.execute(attempt)))
        value, artifact = self.sink.retain(effect)
        if artifact is not None:
            self.observations.artifacts[artifact.path] = artifact
        if isinstance(effect, Record):
            self.observations.records[effect.reference.path] = effect.value
        return value
