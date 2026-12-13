from typing import List, Optional

from sqlalchemy import desc, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import (
    ConversationMessage,
    RecommendationHistory,
    TasteMemory,
    UserProfile,
)


class MusicBotRepository:
    """Repositorio de acceso a datos y búsqueda vectorial con pgvector."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get_or_create_user(
        self,
        telegram_user_id: int,
        username: Optional[str] = None,
        first_name: Optional[str] = None,
    ) -> UserProfile:
        """Obtiene o registra al usuario de Telegram."""
        stmt = select(UserProfile).where(UserProfile.id == telegram_user_id)
        result = await self.session.execute(stmt)
        user = result.scalar_one_or_none()
        if user is None:
            user = UserProfile(
                id=telegram_user_id,
                username=username,
                first_name=first_name,
                taste_summary="",
            )
            self.session.add(user)
            await self.session.commit()
            await self.session.refresh(user)
        return user

    async def update_taste_summary(self, user_id: int, summary: str) -> None:
        """Actualiza el resumen progresivo de gustos del usuario."""
        stmt = (
            update(UserProfile)
            .where(UserProfile.id == user_id)
            .values(taste_summary=summary)
        )
        await self.session.execute(stmt)
        await self.session.commit()

    async def add_message(
        self,
        user_id: int,
        role: str,
        content: str,
        detected_emotion: Optional[str] = None,
        emotion_score: Optional[float] = None,
    ) -> ConversationMessage:
        """Guarda un mensaje en el historial conversacional."""
        msg = ConversationMessage(
            user_id=user_id,
            role=role,
            content=content,
            detected_emotion=detected_emotion,
            emotion_score=emotion_score,
        )
        self.session.add(msg)
        await self.session.commit()
        return msg

    async def get_recent_messages(
        self, user_id: int, limit: int = 6
    ) -> List[ConversationMessage]:
        """Recupera los últimos N mensajes ordenados cronológicamente."""
        stmt = (
            select(ConversationMessage)
            .where(ConversationMessage.user_id == user_id)
            .order_by(desc(ConversationMessage.id))
            .limit(limit)
        )
        result = await self.session.execute(stmt)
        rows = list(result.scalars().all())
        rows.reverse()
        return rows

    async def add_taste_memory(
        self,
        user_id: int,
        memory_text: str,
        polarity: str,
        embedding: List[float],
        emotion_tag: Optional[str] = None,
    ) -> TasteMemory:
        """Inserta una memoria semántica vectorizada (384d)."""
        memory = TasteMemory(
            user_id=user_id,
            memory_text=memory_text,
            polarity=polarity,
            emotion_tag=emotion_tag,
            embedding=embedding,
        )
        self.session.add(memory)
        await self.session.commit()
        return memory

    async def search_relevant_memories(
        self,
        user_id: int,
        query_embedding: List[float],
        top_k: int = 5,
    ) -> List[TasteMemory]:
        """Busca las memorias más similares por distancia coseno en pgvector."""
        stmt = (
            select(TasteMemory)
            .where(TasteMemory.user_id == user_id)
            .order_by(TasteMemory.embedding.cosine_distance(query_embedding))
            .limit(top_k)
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_all_memories(
        self, user_id: int, limit: int = 15
    ) -> List[TasteMemory]:
        """Obtiene las memorias recientes del usuario para mostrar su perfil."""
        stmt = (
            select(TasteMemory)
            .where(TasteMemory.user_id == user_id)
            .order_by(desc(TasteMemory.id))
            .limit(limit)
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def add_recommendation(
        self,
        user_id: int,
        spotify_track_id: str,
        artist: str,
        title: str,
        spotify_url: str,
    ) -> RecommendationHistory:
        """Registra una canción verificada y recomendada al usuario."""
        rec = RecommendationHistory(
            user_id=user_id,
            spotify_track_id=spotify_track_id,
            artist=artist,
            title=title,
            spotify_url=spotify_url,
            feedback="none",
        )
        self.session.add(rec)
        await self.session.commit()
        await self.session.refresh(rec)
        return rec

    async def get_recent_recommendations(
        self, user_id: int, limit: int = 25
    ) -> List[RecommendationHistory]:
        """Obtiene las últimas canciones recomendadas para evitar repeticiones."""
        stmt = (
            select(RecommendationHistory)
            .where(RecommendationHistory.user_id == user_id)
            .order_by(desc(RecommendationHistory.id))
            .limit(limit)
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def update_recommendation_feedback(
        self, rec_id: int, feedback: str
    ) -> Optional[RecommendationHistory]:
        """Actualiza el feedback ('liked' o 'disliked') de una recomendación."""
        stmt = select(RecommendationHistory).where(RecommendationHistory.id == rec_id)
        result = await self.session.execute(stmt)
        rec = result.scalar_one_or_none()
        if rec is None:
            return None
        rec.feedback = feedback
        await self.session.commit()
        await self.session.refresh(rec)
        return rec
