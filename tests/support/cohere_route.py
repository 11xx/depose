from __future__ import annotations

from pathlib import Path


from ai_transcribe.local import transformer_worker
from ai_transcribe.local.assets import LocalError
from ai_transcribe.local.models import import_model, verify_model
from ai_transcribe.local.runtime import install_runtime
from support.local_assets import fake_installer
from support.transformer_worker import model


def install(policy, tmp_path, profile="cpu"):
    for engine in ("cohere-transcribe", "qwen3-align"):
        root, _ = model(tmp_path, engine)
        import_model(root, paths=policy.paths, name=engine)
        install_runtime(profile, paths=policy.paths, engine=engine, installer=fake_installer)


def engine_worker(policy, tmp_path, monkeypatch, calls, *, failure=None, null=False):
    class Backend:
        def __init__(self, engine):
            self.engine = engine
            self.windows = 0
        def infer(self, audio, language, text=None):
            assert len(audio) <= (35 if self.engine == "cohere-transcribe" else 300) * 16000 and language == "pt"
            if self.engine == "cohere-transcribe":
                self.windows += 1
                native = {"text": " Example text ", "raw": [" Example text "]}
                if failure == "repetition":
                    native = {"text": "你好世界" * 3, "raw": ["你好世界" * 3]}
                if failure == "truncation" or failure == "mixed-truncation" and self.windows == 1:
                    native["generation"] = {"generated_tokens": 1000, "max_new_tokens": 1000,
                                            "limit_reached": True, "eos_reached": False, "stop_reason": "max-new-tokens"}
                return native
            assert text == ("你好世界" * 3 if failure == "repetition" else " Example text ")
            if failure == "repetition":
                units = [{"word": char, "start": i * .05, "end": (i + 1) * .05, "matched": True}
                         for i, char in enumerate(text)]
                return {"text": text, "raw": units, "units": units, "word_lists": [list(text)]}
            if failure == "inference":
                raise RuntimeError("example alignment failure")
            units = [{"word": "Example", "start": .25, "end": .75, "matched": True},
                     {"word": "text", "start": None if null else .8,
                      "end": None if null else 1.1, "matched": not null}]
            if failure == "no-match":
                units = [{**u, "start": None, "end": None, "matched": False} for u in units]
            return {"text": text, "raw": units, "units": units, "word_lists": [["Example", "text"]]}
    monkeypatch.setattr(transformer_worker, "load_backend", lambda engine, *args: Backend(engine))

    def run(request_path, output_path, *, engine, profile, model_digest, compute_type, **options):
        calls.append(engine)
        if engine == "qwen3-align" and failure == "startup":
            raise LocalError("engine-not-installed", "example missing aligner", "Install the aligner explicitly.")
        assets = verify_model(model_digest, paths=policy.paths)
        cache = tmp_path / f"hub-{len(calls)}"
        cache.mkdir()
        return transformer_worker.run_worker(request_path, output_path, engine=engine, device=profile,
            compute_type=compute_type, model_path=Path(assets["path"]), model_manifest_digest=model_digest, hub_cache=cache)
    return run
