import asyncio
import time
from dataclasses import dataclass
from typing import List, Optional

import httpx

from app.config import get_settings


@dataclass
class VerifiedTrack:
    """Canción verificada contra Spotify Web API con metadatos y preview opcional."""

    spotify_track_id: str
    artist: str
    title: str
    album: str
    spotify_url: str
    cover_url: Optional[str]
    preview_url: Optional[str]
    preview_source: Optional[str]  # 'spotify' | 'deezer' | 'itunes' | None


class MusicVerifier:
    """Capa anti-alucinaciones: valida canciones en Spotify y busca audio 30s."""

    SPOTIFY_TOKEN_URL = "https://accounts.spotify.com/api/token"
    SPOTIFY_SEARCH_URL = "https://api.spotify.com/v1/search"
    DEEZER_SEARCH_URL = "https://api.deezer.com/search"
    ITUNES_SEARCH_URL = "https://itunes.apple.com/search"

    def __init__(
        self,
        client_id: Optional[str] = None,
        client_secret: Optional[str] = None,
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        settings = get_settings()
        self.client_id = client_id if client_id is not None else settings.spotify_client_id
        self.client_secret = (
            client_secret if client_secret is not None else settings.spotify_client_secret
        )
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(timeout=10.0)
        self._access_token: Optional[str] = None
        self._token_expires_at: float = 0.0
        self._token_lock: Optional[asyncio.Lock] = None

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def _get_spotify_token(self) -> str:
        """Obtiene y cachea el token de Client Credentials de Spotify."""
        now = time.monotonic()
        if self._access_token and now < self._token_expires_at:
            return self._access_token

        if self._token_lock is None:
            self._token_lock = asyncio.Lock()

        async with self._token_lock:
            now = time.monotonic()
            if self._access_token and now < self._token_expires_at:
                return self._access_token

            if not self.client_id or not self.client_secret:
                raise ValueError(
                    "Faltan SPOTIFY_CLIENT_ID o SPOTIFY_CLIENT_SECRET en la configuración."
                )

            response = await self._client.post(
                self.SPOTIFY_TOKEN_URL,
                data={"grant_type": "client_credentials"},
                auth=(self.client_id, self.client_secret),
            )
            response.raise_for_status()
            payload = response.json()
            self._access_token = payload["access_token"]
            expires_in = int(payload.get("expires_in", 3600))
            self._token_expires_at = time.monotonic() + max(expires_in - 60, 60)
            return self._access_token

    @staticmethod
    def _primary_artist(artist: str) -> str:
        """Primer artista de una cadena tipo 'A, B' (la búsqueda precisa
        con varios artistas entre comillas solía no devolver resultados)."""
        return artist.split(",")[0].strip() or artist

    async def _fetch_deezer_preview(self, artist: str, title: str) -> Optional[str]:
        """Consulta Deezer API (sin auth) para obtener un clip MP3 de 30s.

        Se prueban varias formas de búsqueda: la precisa con comillas falla
        a menudo en vivo (p. ej. Audioslave/Cochise devolvía vacío), así que
        se reintenta con texto plano y solo con el primer artista.
        """
        primary = self._primary_artist(artist)
        queries = [
            f'artist:"{primary}" track:"{title}"',
            f"{primary} {title}",
            f"{title} {primary}",
        ]
        for query in queries:
            try:
                resp = await self._client.get(
                    self.DEEZER_SEARCH_URL,
                    params={"q": query, "limit": 5},
                )
                resp.raise_for_status()
                for item in resp.json().get("data", []):
                    preview = item.get("preview")
                    if preview:
                        return str(preview)
            except Exception:
                continue
        return None

    async def _fetch_itunes_preview(self, artist: str, title: str) -> Optional[str]:
        """Consulta iTunes Search API (sin auth) como segundo respaldo de audio."""
        primary = self._primary_artist(artist)
        for term in (f"{primary} {title}", f"{artist} {title}"):
            try:
                resp = await self._client.get(
                    self.ITUNES_SEARCH_URL,
                    params={"term": term, "entity": "song", "limit": 5},
                )
                resp.raise_for_status()
                for item in resp.json().get("results", []):
                    preview = item.get("previewUrl")
                    if preview:
                        return str(preview)
            except Exception:
                continue
        return None

    async def _resolve_preview_fallback(
        self, artist: str, title: str
    ) -> tuple:
        """Intenta obtener MP3 de 30s desde Deezer y luego iTunes."""
        deezer_url = await self._fetch_deezer_preview(artist, title)
        if deezer_url:
            return deezer_url, "deezer"

        itunes_url = await self._fetch_itunes_preview(artist, title)
        if itunes_url:
            return itunes_url, "itunes"

        return None, None

    async def verify_track(self, artist: str, title: str) -> Optional[VerifiedTrack]:
        """Valida que la canción exista en Spotify y resuelve enlace + audio 30s."""
        token = await self._get_spotify_token()
        headers = {"Authorization": f"Bearer {token}"}

        # Búsqueda precisa primero; si no hay resultados, búsqueda abierta
        queries = [f"track:{title} artist:{artist}", f"{title} {artist}"]
        item = None
        for query in queries:
            resp = await self._client.get(
                self.SPOTIFY_SEARCH_URL,
                headers=headers,
                params={"q": query, "type": "track", "limit": 3},
            )
            resp.raise_for_status()
            items = resp.json().get("tracks", {}).get("items", [])
            if items:
                item = items[0]
                break

        if item is None:
            return None

        canonical_title = item.get("name", title)
        artists = item.get("artists", [])
        canonical_artist = (
            ", ".join(a.get("name", "") for a in artists if a.get("name")) or artist
        )
        album_obj = item.get("album", {})
        album_name = album_obj.get("name", "")
        images = album_obj.get("images", [])
        cover_url = images[0].get("url") if images else None
        spotify_url = item.get("external_urls", {}).get("spotify", "")

        preview_url = item.get("preview_url")
        preview_source: Optional[str] = "spotify" if preview_url else None

        if not preview_url:
            preview_url, preview_source = await self._resolve_preview_fallback(
                canonical_artist, canonical_title
            )

        return VerifiedTrack(
            spotify_track_id=item["id"],
            artist=canonical_artist,
            title=canonical_title,
            album=album_name,
            spotify_url=spotify_url,
            cover_url=cover_url,
            preview_url=preview_url,
            preview_source=preview_source,
        )

    async def verify_tracks(self, candidates: List[tuple]) -> List[Optional[VerifiedTrack]]:
        """Verifica una lista de pares (artist, title) en paralelo."""
        tasks = [self.verify_track(artist, title) for artist, title in candidates]
        return list(await asyncio.gather(*tasks))
