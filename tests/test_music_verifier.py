import httpx
import pytest

from app.music.verifier import MusicVerifier


@pytest.mark.asyncio
async def test_spotify_verify_with_deezer_preview_fallback():
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "accounts.spotify.com/api/token" in url:
            return httpx.Response(200, json={"access_token": "tok_123", "expires_in": 3600})
        if "api.spotify.com/v1/search" in url:
            return httpx.Response(
                200,
                json={
                    "tracks": {
                        "items": [
                            {
                                "id": "sp_track_1",
                                "name": "Cochise",
                                "artists": [{"name": "Audioslave"}],
                                "album": {
                                    "name": "Audioslave",
                                    "images": [{"url": "https://img.example/cover.jpg"}],
                                },
                                "external_urls": {
                                    "spotify": "https://open.spotify.com/track/sp_track_1"
                                },
                                "preview_url": None,
                            }
                        ]
                    }
                },
            )
        if "api.deezer.com/search" in url:
            return httpx.Response(
                200,
                json={"data": [{"preview": "https://cdn.deezer.com/preview_cochise.mp3"}]},
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        verifier = MusicVerifier(
            client_id="cid", client_secret="csec", http_client=client
        )
        track = await verifier.verify_track("Audioslave", "Cochise")

    assert track is not None
    assert track.spotify_track_id == "sp_track_1"
    assert track.artist == "Audioslave"
    assert track.title == "Cochise"
    assert track.preview_url == "https://cdn.deezer.com/preview_cochise.mp3"
    assert track.preview_source == "deezer"


@pytest.mark.asyncio
async def test_spotify_track_not_found_returns_none():
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "accounts.spotify.com/api/token" in url:
            return httpx.Response(200, json={"access_token": "tok_123", "expires_in": 3600})
        if "api.spotify.com/v1/search" in url:
            return httpx.Response(200, json={"tracks": {"items": []}})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        verifier = MusicVerifier(
            client_id="cid", client_secret="csec", http_client=client
        )
        track = await verifier.verify_track("Banda Inventada", "Canción Inexistente")

    assert track is None
