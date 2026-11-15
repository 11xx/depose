

from ai_transcribe.settings import settings_path


def configure(text):
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


BASE = ("/srv/media/example.webm", "/srv/bundles/example")
