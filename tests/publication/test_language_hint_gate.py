from dataclasses import replace




def test_provider_cli_warns_explicit_also_before_dispatch(capsys):
    from ai_transcribe.provider_cli import warn_explicit_language_hints
    from ai_transcribe.surface import ProvideRequest
    request = ProvideRequest("example.wav", "example-bundle", also=("openrouter:example/needs-hint",))
    warn_explicit_language_hints(request)
    assert "language-hint-required" in capsys.readouterr().err
    warn_explicit_language_hints(replace(request, languages=("fr",)))
    assert capsys.readouterr().err == ""
