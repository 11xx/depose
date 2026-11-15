from ai_transcribe.setups import resolve




def test_provider_cli_warns_explicit_also_before_dispatch(capsys):
    from ai_transcribe.provider_cli import warn_explicit_language_hints
    request = resolve(call={"source.location": "example.wav", "output.bundle_dir": "example-bundle", "routing.also": ("openrouter:example/needs-hint",)})
    warn_explicit_language_hints(request)
    assert "language-hint-required" in capsys.readouterr().err
    warn_explicit_language_hints(request.with_values({"hints.languages": ("fr",)}))
    assert capsys.readouterr().err == ""
