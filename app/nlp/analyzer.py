import asyncio
from dataclasses import dataclass
from typing import Any, List, Optional

from app.config import get_settings


@dataclass
class EmotionResult:
    """Resultado de clasificación emocional en español."""

    label: str
    score: float


@dataclass
class NLPAnalysisResult:
    """Salida combinada del pipeline PLN local (emoción + embedding 384d)."""

    emotion: EmotionResult
    embedding: List[float]


class HybridNLPAnalyzer:
    """Pipeline local de PLN: embeddings multilingües y detección de emociones."""

    def __init__(
        self,
        embedding_model_name: Optional[str] = None,
        emotion_model_name: Optional[str] = None,
    ) -> None:
        settings = get_settings()
        self.embedding_model_name = (
            embedding_model_name or settings.embedding_model_name
        )
        self.emotion_model_name = emotion_model_name or settings.emotion_model_name
        self._embedder: Optional[Any] = None
        self._emotion_pipeline: Optional[Any] = None

    def load(self) -> None:
        """Carga los modelos locales en memoria (ejecutar en startup o thread)."""
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(self.embedding_model_name)

        if self._emotion_pipeline is None:
            from transformers import pipeline

            self._emotion_pipeline = pipeline(
                "text-classification",
                model=self.emotion_model_name,
                truncation=True,
                max_length=128,
            )

    @property
    def is_loaded(self) -> bool:
        return self._embedder is not None and self._emotion_pipeline is not None

    def _embed_sync(self, text: str) -> List[float]:
        if self._embedder is None:
            self.load()
        vector = self._embedder.encode(text, normalize_embeddings=True)
        return vector.tolist()

    def _emotion_sync(self, text: str) -> EmotionResult:
        if self._emotion_pipeline is None:
            self.load()
        outputs = self._emotion_pipeline(text)
        top = outputs[0] if isinstance(outputs, list) and outputs else {}
        return EmotionResult(
            label=str(top.get("label", "others")),
            score=float(top.get("score", 0.0)),
        )

    async def embed_text(self, text: str) -> List[float]:
        """Genera un embedding L2-normalizado de forma asíncrona."""
        return await asyncio.to_thread(self._embed_sync, text)

    async def analyze_emotion(self, text: str) -> EmotionResult:
        """Clasifica la emoción predominante del texto en español."""
        return await asyncio.to_thread(self._emotion_sync, text)

    async def analyze(self, text: str) -> NLPAnalysisResult:
        """Ejecuta emoción + embedding en paralelo lógico sin bloquear el event loop."""
        emotion_task = self.analyze_emotion(text)
        embed_task = self.embed_text(text)
        emotion, embedding = await asyncio.gather(emotion_task, embed_task)
        return NLPAnalysisResult(emotion=emotion, embedding=embedding)
