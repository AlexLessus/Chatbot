import logging
from pathlib import Path
from typing import List, Optional
from urllib.parse import urlparse

import httpx
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, InputFile, Update
from telegram.constants import ChatAction, ParseMode
from telegram.ext import ContextTypes

from app.config import get_settings
from app.db.repository import MusicBotRepository
from app.llm.gemini_service import BotTurnResponse, GeminiMusicBrain, TrackCandidate
from app.music.verifier import MusicVerifier, VerifiedTrack
from app.nlp.analyzer import HybridNLPAnalyzer

logger = logging.getLogger(__name__)


class BotOrchestrator:
    """Orquesta el flujo PLN -> pgvector -> Gemini -> Spotify/Audio -> Telegram."""

    def __init__(
        self,
        session_factory,
        nlp_analyzer: HybridNLPAnalyzer,
        music_verifier: MusicVerifier,
        llm_brain: GeminiMusicBrain,
    ) -> None:
        self.session_factory = session_factory
        self.nlp = nlp_analyzer
        self.verifier = music_verifier
        self.llm = llm_brain
        self.settings = get_settings()

    @staticmethod
    def _build_track_keyboard(rec_id: int) -> InlineKeyboardMarkup:
        return InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton("🔥 Me gustó", callback_data=f"fb:like:{rec_id}"),
                    InlineKeyboardButton(
                        "👎 No es mi vibe", callback_data=f"fb:dislike:{rec_id}"
                    ),
                ],
                [InlineKeyboardButton("🎲 Otra más", callback_data=f"more:{rec_id}")],
            ]
        )

    async def handle_start(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        """Saludo inicial sin formularios."""
        if not update.effective_user or not update.message:
            return

        async with self.session_factory() as session:
            repo = MusicBotRepository(session)
            await repo.get_or_create_user(
                telegram_user_id=update.effective_user.id,
                username=update.effective_user.username,
                first_name=update.effective_user.first_name,
            )

        name = update.effective_user.first_name or "compa"
        await update.message.reply_text(
            f"¡Qué onda, {name}! 🎧 Soy tu amigo melómano.\n\n"
            "No te voy a hacer cuestionarios aburridos: solo cuéntame qué estás haciendo, "
            "cómo te sientes o qué traes en mente y te paso 1 o 2 rolas que sí encajen.\n\n"
            "Comandos útiles:\n"
            "• /ayuda — Qué puedo hacer, ejemplos y límites\n"
            "• /perfil — Ver tus gustos aprendidos\n"
            "• /adios — Despedirnos cuando termines"
        )

    async def handle_help(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        """Explica el propósito, ejemplos de uso y límites del bot."""
        if not update.message:
            return
        await update.message.reply_text(
            "🎧 *Guía rápida de tu Amigo Melómano*\n\n"
            "*¿Qué puedo hacer?*\n"
            "• Recomendarte de 1 a 3 canciones verificadas en Spotify según tu estado de ánimo o actividad.\n"
            "• Recordar tus gustos y rechazos en conversaciones futuras.\n"
            "• Enviarte un adelanto de 30s (cuando está disponible) y el enlace directo.\n\n"
            "*Ejemplos:*\n"
            "• _\"Voy saliendo al gym, algo pesado pero sin electrónica\"_\n"
            "• _\"Ando manejando de noche y lloviendo\"_\n"
            "• _\"Ando medio bajoneado\"_\n\n"
            "*Límites:*\n"
            "• Por ahora solo entiendo mensajes de texto (no notas de voz ni imágenes).\n"
            "• No descargo MP3 completos ni respondo temas ajenos a la música.\n\n"
            "Usa /perfil para ver tu memoria musical o /adios para cerrar la charla.",
            parse_mode=ParseMode.MARKDOWN,
        )

    async def handle_farewell(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        """Cierre amigable de la conversación."""
        if not update.message:
            return
        name = update.effective_user.first_name if update.effective_user else "compa"
        await update.message.reply_text(
            f"¡Sale, {name}! Disfruta esas rolas 🎶. Aquí ando cuando necesites otra recomendación. ¡Nos vemos!"
        )

    async def handle_non_text_message(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        """Maneja notas de voz, imágenes o stickers sin bloquear el flujo."""
        if not update.message:
            return
        await update.message.reply_text(
            "Por ahora solo puedo leer mensajes de texto 😅 (todavía no proceso notas de voz, fotos ni stickers).\n"
            "Escríbeme cómo te sientes o qué estás haciendo y te paso unas rolas."
        )

    async def handle_profile(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        """Muestra el perfil de gustos y memorias vectoriales aprendidas."""
        if not update.effective_user or not update.message:
            return

        async with self.session_factory() as session:
            repo = MusicBotRepository(session)
            user = await repo.get_or_create_user(
                telegram_user_id=update.effective_user.id,
                username=update.effective_user.username,
                first_name=update.effective_user.first_name,
            )
            memories = await repo.get_all_memories(user.id, limit=8)

        summary = user.taste_summary or "Todavía nos estamos conociendo, ¡platícame qué te gusta!"
        mem_lines = [f"• [{m.polarity}] {m.memory_text}" for m in memories]
        mem_block = "\n".join(mem_lines) if mem_lines else "• Sin memorias registradas aún."

        await update.message.reply_text(
            f"🎼 *Tu Perfil Melómano*\n\n"
            f"*Resumen:* {summary}\n\n"
            f"*Memorias recientes (pgvector):*\n{mem_block}",
            parse_mode=ParseMode.MARKDOWN,
        )

    @staticmethod
    async def _download_bytes(url: Optional[str]) -> Optional[bytes]:
        """Descarga un archivo remoto (audio/carátula) y devuelve sus bytes.

        Subir los bytes ya descargados es mucho más fiable que pasarle a
        Telegram la URL remota: para `thumbnail` Telegram no descarga de
        forma consistente una URL HTTPS (debe ser un archivo subido), y ese
        rechazo hacía fallar todo el `reply_audio` y caer a la foto.
        """
        if not url:
            return None
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(20.0), follow_redirects=True
            ) as client:
                resp = await client.get(url)
                resp.raise_for_status()
                content = resp.content
                # Un preview de 30 s pesa < 2 MB; se descarta cualquier cosa
                # vacía o desproporcionada (p. ej. una página de error HTML).
                if content and len(content) <= 20 * 1024 * 1024:
                    return content
                logger.warning("Descarga descartada por tamaño (%s): %s", len(content), url)
        except Exception as exc:
            logger.warning("No se pudo descargar %s: %s", url, exc)
        return None

    async def _send_verified_track(
        self,
        message,
        track: VerifiedTrack,
        candidate: TrackCandidate,
        rec_id: int,
    ) -> None:
        """Envía el preview MP3 (Deezer) con carátula de Spotify + enlace a Spotify."""
        caption = (
            f"🎵 *{track.title}* — {track.artist}\n"
            f"_{candidate.friend_comment}_\n\n"
            f"🔗 [Escuchar en Spotify]({track.spotify_url})"
        )
        keyboard = self._build_track_keyboard(rec_id)

        if track.preview_url:
            common = dict(
                title=track.title,
                performer=track.artist,
                caption=caption,
                parse_mode=ParseMode.MARKDOWN,
                reply_markup=keyboard,
            )
            # Intento 1 (fiable): subir los BYTES del audio y de la carátula.
            # Pasar `thumbnail=<URL remota>` hacía que Telegram rechazara el
            # envío completo y se cayera silenciosamente a reply_photo.
            audio_bytes = await self._download_bytes(track.preview_url)
            cover_bytes = await self._download_bytes(track.cover_url)
            attempts = []
            if audio_bytes:
                suffix = Path(urlparse(track.preview_url).path).suffix.lower()
                if suffix not in {".mp3", ".m4a"}:
                    suffix = ".mp3"
                attempts.append(
                    dict(
                        audio=InputFile(audio_bytes, filename=f"preview{suffix}"),
                        thumbnail=cover_bytes,
                        **common,
                    )
                )
            # Intento 2: URL remota del audio, SIN thumbnail remoto.
            attempts.append(dict(audio=track.preview_url, **common))
            for attempt in attempts:
                try:
                    await message.reply_audio(**attempt)
                    return
                except Exception as exc:
                    logger.warning(
                        "Fallo enviando audio preview (%s): %s",
                        track.preview_url,
                        exc,
                    )

        if track.cover_url:
            try:
                await message.reply_photo(
                    photo=track.cover_url,
                    caption=caption,
                    parse_mode=ParseMode.MARKDOWN,
                    reply_markup=keyboard,
                )
                return
            except Exception as exc:
                logger.warning("Fallo enviando carátula (%s): %s", track.cover_url, exc)

        await message.reply_text(
            caption,
            parse_mode=ParseMode.MARKDOWN,
            reply_markup=keyboard,
            disable_web_page_preview=False,
        )

    async def _run_recommendation_turn(
        self,
        message,
        telegram_user_id: int,
        username: Optional[str],
        first_name: Optional[str],
        user_text: str,
        force_new_alternative: bool = False,
    ) -> None:
        """Ejecuta el pipeline completo para un turno conversacional."""
        # 1. Análisis PLN local (emoción + embedding 384d)
        nlp_result = await self.nlp.analyze(user_text)

        async with self.session_factory() as session:
            repo = MusicBotRepository(session)
            user = await repo.get_or_create_user(
                telegram_user_id=telegram_user_id,
                username=username,
                first_name=first_name,
            )

            # 2. Recuperar contexto RAG + historial + canciones recientes
            memories = await repo.search_relevant_memories(
                user_id=user.id,
                query_embedding=nlp_result.embedding,
                top_k=self.settings.rag_top_k,
            )
            recent_msgs = await repo.get_recent_messages(
                user_id=user.id, limit=self.settings.history_window_size
            )
            recent_recs = await repo.get_recent_recommendations(
                user_id=user.id, limit=self.settings.recent_tracks_limit
            )

            if not force_new_alternative:
                await repo.add_message(
                    user_id=user.id,
                    role="user",
                    content=user_text,
                    detected_emotion=nlp_result.emotion.label,
                    emotion_score=nlp_result.emotion.score,
                )

            memory_texts = [f"[{m.polarity}] {m.memory_text}" for m in memories]
            history_texts = [f"{m.role}: {m.content}" for m in recent_msgs]
            recent_track_labels = [f"{r.title} - {r.artist}" for r in recent_recs]

            # 3. Consultar cerebro Gemini con Structured Outputs
            bot_turn: BotTurnResponse = await self.llm.generate_turn(
                user_message=user_text,
                emotion_label=nlp_result.emotion.label,
                emotion_score=nlp_result.emotion.score,
                taste_summary=user.taste_summary,
                relevant_memories=memory_texts,
                recent_messages=history_texts,
                recent_tracks=recent_track_labels,
                force_new_alternative=force_new_alternative,
            )

            # 4. Actualizar memoria progresiva si Gemini extrajo un nuevo gusto
            if bot_turn.extracted_taste_memory:
                mem_embedding = await self.nlp.embed_text(bot_turn.extracted_taste_memory)
                await repo.add_taste_memory(
                    user_id=user.id,
                    memory_text=bot_turn.extracted_taste_memory,
                    polarity=bot_turn.memory_polarity or "context",
                    embedding=mem_embedding,
                    emotion_tag=nlp_result.emotion.label,
                )
            if bot_turn.updated_taste_summary:
                await repo.update_taste_summary(user.id, bot_turn.updated_taste_summary)

            # 5. Enviar respuesta principal del amigo melómano
            await message.reply_text(bot_turn.reply_text)
            await repo.add_message(
                user_id=user.id,
                role="assistant",
                content=bot_turn.reply_text,
            )

            # 6. Verificar canciones candidatas en Spotify (+ fallback MP3)
            if bot_turn.tracks:
                candidates = bot_turn.tracks[:3]
                verified_list = await self.verifier.verify_tracks(
                    [(c.artist, c.title) for c in candidates]
                )
                sent_any = False
                for candidate, verified in zip(candidates, verified_list):
                    if verified is None:
                        logger.info(
                            "Canción descartada por no verificarse en Spotify: %s - %s",
                            candidate.artist,
                            candidate.title,
                        )
                        continue
                    rec = await repo.add_recommendation(
                        user_id=user.id,
                        spotify_track_id=verified.spotify_track_id,
                        artist=verified.artist,
                        title=verified.title,
                        spotify_url=verified.spotify_url,
                    )
                    await self._send_verified_track(message, verified, candidate, rec.id)
                    sent_any = True

                if not sent_any:
                    await message.reply_text(
                        "Hmm, se me cruzaron los cables buscando esas rolas en Spotify 😅. "
                        "¿Me das otra pista de qué mood traes?"
                    )

    async def handle_text_message(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        """Maneja mensajes de texto entrantes de Telegram con validación básica."""
        if not update.effective_user or not update.message or not update.message.text:
            return

        user_text = update.message.text.strip()
        if not user_text:
            await update.message.reply_text(
                "Me llegó un mensaje vacío 😅. Cuéntame qué mood traes."
            )
            return
        if len(user_text) > 1000:
            await update.message.reply_text(
                "¡Aguanta, qué textote! 😅 Resúmeme en un par de líneas qué estás haciendo o cómo te sientes."
            )
            return

        await update.message.chat.send_action(ChatAction.TYPING)
        try:
            await self._run_recommendation_turn(
                message=update.message,
                telegram_user_id=update.effective_user.id,
                username=update.effective_user.username,
                first_name=update.effective_user.first_name,
                user_text=user_text,
                force_new_alternative=False,
            )
        except Exception as exc:
            logger.exception("Error procesando mensaje: %s", exc)
            await update.message.reply_text(
                "Aguántame tantito, se me fue la señal por un segundo 🎧. ¿Me lo repites?"
            )

    async def handle_callback_query(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        """Procesa botones inline: 🔥 Me gustó, 👎 No es mi vibe, 🎲 Otra más."""
        query = update.callback_query
        if not query or not query.data or not update.effective_user:
            return

        await query.answer()
        parts = query.data.split(":")

        if len(parts) == 3 and parts[0] == "fb":
            action, rec_id_str = parts[1], parts[2]
            feedback = "liked" if action == "like" else "disliked"
            async with self.session_factory() as session:
                repo = MusicBotRepository(session)
                rec = await repo.update_recommendation_feedback(int(rec_id_str), feedback)
                if rec is not None:
                    mem_text = (
                        f"Le encantó la canción '{rec.title}' de {rec.artist}"
                        if feedback == "liked"
                        else f"No le gustó la canción '{rec.title}' de {rec.artist}"
                    )
                    mem_vec = await self.nlp.embed_text(mem_text)
                    await repo.add_taste_memory(
                        user_id=update.effective_user.id,
                        memory_text=mem_text,
                        polarity="like" if feedback == "liked" else "dislike",
                        embedding=mem_vec,
                    )
            ack = "🔥 ¡Anotado en tu perfil!" if feedback == "liked" else "👎 Entendido, tomo nota para no irme por ahí."
            await query.message.reply_text(ack)
            return

        if len(parts) == 2 and parts[0] == "more":
            await query.message.chat.send_action(ChatAction.TYPING)
            await self._run_recommendation_turn(
                message=query.message,
                telegram_user_id=update.effective_user.id,
                username=update.effective_user.username,
                first_name=update.effective_user.first_name,
                user_text="Dame otra rola alternativa con un vibe parecido pero diferente artista.",
                force_new_alternative=True,
            )
