import pytest
import telegram
from telegram import InputFile

from app.bot.handlers import BotOrchestrator
from app.llm.gemini_service import TrackCandidate
from app.music.verifier import VerifiedTrack


def make_orchestrator():
    return BotOrchestrator.__new__(BotOrchestrator)


def make_track(preview_url="https://cdn.example/preview.mp3"):
    return VerifiedTrack(
        spotify_track_id="sp1",
        artist="Audioslave",
        title="Cochise",
        album="Audioslave",
        spotify_url="https://open.spotify.com/track/sp1",
        cover_url="https://img.example/cover.jpg",
        preview_url=preview_url,
        preview_source="deezer",
    )


CANDIDATE = TrackCandidate(
    artist="Audioslave", title="Cochise", friend_comment="Te prende al instante."
)


class FakeMessage:
    def __init__(self, fail_audio=False):
        self.audio_calls = []
        self.photo_calls = []
        self.text_calls = []
        self.fail_audio = fail_audio

    async def reply_audio(self, **kwargs):
        self.audio_calls.append(kwargs)
        if self.fail_audio:
            raise telegram.error.BadRequest("wrong file identifier")

    async def reply_photo(self, **kwargs):
        self.photo_calls.append(kwargs)

    async def reply_text(self, *args, **kwargs):
        self.text_calls.append((args, kwargs))


@pytest.mark.asyncio
async def test_preview_is_uploaded_as_bytes_with_cover_bytes(monkeypatch):
    """Regresión: el thumbnail ya no se pasa como URL remota (Telegram lo
    rechazaba y el preview nunca llegaba; caía a la foto)."""
    orch = make_orchestrator()

    async def fake_download(url):
        data = b"fake-audio" if url.endswith(".mp3") else b"fake-cover"
        return data

    monkeypatch.setattr(orch, "_download_bytes", fake_download)
    msg = FakeMessage()
    await orch._send_verified_track(msg, make_track(), CANDIDATE, rec_id=1)

    assert len(msg.audio_calls) == 1
    assert msg.photo_calls == []
    call = msg.audio_calls[0]
    assert isinstance(call["audio"], InputFile)
    assert call["audio"].filename == "preview.mp3"
    assert call["thumbnail"] == b"fake-cover"
    assert "Cochise" in call["caption"]


@pytest.mark.asyncio
async def test_preview_falls_back_to_url_without_remote_thumbnail(monkeypatch):
    """Si no se puede descargar el audio, se reintenta por URL pero SIN
    thumbnail remoto (esa era la combinación que Telegram rechazaba)."""
    orch = make_orchestrator()

    async def fake_download(url):
        return None

    monkeypatch.setattr(orch, "_download_bytes", fake_download)
    msg = FakeMessage()
    await orch._send_verified_track(msg, make_track(), CANDIDATE, rec_id=1)

    assert len(msg.audio_calls) == 1
    assert msg.audio_calls[0]["audio"] == "https://cdn.example/preview.mp3"
    assert "thumbnail" not in msg.audio_calls[0]
    assert msg.photo_calls == []


@pytest.mark.asyncio
async def test_preview_failure_falls_back_to_photo(monkeypatch):
    orch = make_orchestrator()

    async def fake_download(url):
        return b"bytes"

    monkeypatch.setattr(orch, "_download_bytes", fake_download)
    msg = FakeMessage(fail_audio=True)
    await orch._send_verified_track(msg, make_track(), CANDIDATE, rec_id=1)

    assert len(msg.audio_calls) >= 1
    assert len(msg.photo_calls) == 1


@pytest.mark.asyncio
async def test_itunes_m4a_preview_keeps_m4a_extension(monkeypatch):
    orch = make_orchestrator()

    async def fake_download(url):
        return b"audio-bytes"

    monkeypatch.setattr(orch, "_download_bytes", fake_download)
    msg = FakeMessage()
    await orch._send_verified_track(
        msg,
        make_track(preview_url="https://audio-ssl.itunes/apple/preview.m4a"),
        CANDIDATE,
        rec_id=1,
    )
    assert msg.audio_calls[0]["audio"].filename == "preview.m4a"
