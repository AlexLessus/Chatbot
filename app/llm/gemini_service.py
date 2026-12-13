import asyncio
from typing import List, Literal, Optional

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from app.config import get_settings
from app.llm.prompts import SYSTEM_PROMPT, build_user_context_prompt


class TrackCandidate(BaseModel):
    """Canción candidata propuesta por el LLM antes de verificar en Spotify."""

    artist: str = Field(..., description="Nombre del artista o banda")
    title: str = Field(..., description="Título exacto de la canción")
    friend_comment: str = Field(
        ...,
        description="Comentario breve y casual de por qué encaja con el momento del usuario",
    )


class BotTurnResponse(BaseModel):
    """Respuesta estructurada del cerebro conversacional."""

    needs_clarification: bool = Field(
        ...,
        description="True si conviene preguntar antes de recomendar música",
    )
    reply_text: str = Field(
        ...,
        description="Mensaje principal en tono de amigo cercano para enviar por Telegram",
    )
    tracks: List[TrackCandidate] = Field(
        default_factory=list,
        max_length=3,
        description="Entre 0 y 3 canciones recomendadas",
    )
    extracted_taste_memory: Optional[str] = Field(
        default=None,
        description="Nueva preferencia o contexto musical detectado para guardar en pgvector",
    )
    memory_polarity: Optional[Literal["like", "dislike", "context"]] = Field(
        default=None,
        description="Polaridad de la memoria extraída",
    )
    updated_taste_summary: Optional[str] = Field(
        default=None,
        description="Resumen actualizado de gustos del usuario si cambió algo relevante",
    )


class GeminiMusicBrain:
    """Cliente asíncrono sobre Google Gemini con Structured Outputs."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
    ) -> None:
        settings = get_settings()
        self.api_key = api_key if api_key is not None else settings.gemini_api_key
        self.model_name = model_name or settings.gemini_model
        self._client: Optional[genai.Client] = None

    def _get_client(self) -> genai.Client:
        if self._client is None:
            if not self.api_key:
                raise ValueError("Falta GEMINI_API_KEY en la configuración.")
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def _generate_sync(self, prompt_content: str) -> BotTurnResponse:
        client = self._get_client()
        response = client.models.generate_content(
            model=self.model_name,
            contents=prompt_content,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.8,
                response_mime_type="application/json",
                response_schema=BotTurnResponse,
            ),
        )
        if response.parsed is not None and isinstance(response.parsed, BotTurnResponse):
            return response.parsed
        return BotTurnResponse.model_validate_json(response.text)

    async def generate_turn(
        self,
        user_message: str,
        emotion_label: str,
        emotion_score: float,
        taste_summary: str,
        relevant_memories: List[str],
        recent_messages: List[str],
        recent_tracks: List[str],
        force_new_alternative: bool = False,
    ) -> BotTurnResponse:
        """Genera la respuesta estructurada del bot sin bloquear el event loop."""
        prompt = build_user_context_prompt(
            user_message=user_message,
            emotion_label=emotion_label,
            emotion_score=emotion_score,
            taste_summary=taste_summary,
            relevant_memories=relevant_memories,
            recent_messages=recent_messages,
            recent_tracks=recent_tracks,
            force_new_alternative=force_new_alternative,
        )
        return await asyncio.to_thread(self._generate_sync, prompt)
