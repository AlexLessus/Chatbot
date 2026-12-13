import pytest

from app.nlp.analyzer import EmotionResult, HybridNLPAnalyzer, NLPAnalysisResult


class DummyEmbedder:
    def encode(self, text: str, normalize_embeddings: bool = True):
        class Vec:
            def tolist(self):
                return [0.1] * 384

        return Vec()


def dummy_emotion_pipeline(text: str):
    if "bajoneado" in text.lower():
        return [{"label": "sadness", "score": 0.91}]
    return [{"label": "joy", "score": 0.85}]


@pytest.mark.asyncio
async def test_hybrid_nlp_analyzer_returns_emotion_and_384d_embedding():
    analyzer = HybridNLPAnalyzer()
    analyzer._embedder = DummyEmbedder()
    analyzer._emotion_pipeline = dummy_emotion_pipeline

    result = await analyzer.analyze("Ando algo bajoneado hoy")

    assert isinstance(result, NLPAnalysisResult)
    assert isinstance(result.emotion, EmotionResult)
    assert result.emotion.label == "sadness"
    assert result.emotion.score == pytest.approx(0.91)
    assert len(result.embedding) == 384
