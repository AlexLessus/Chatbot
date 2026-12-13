import pytest
from pydantic import ValidationError

from app.llm.gemini_service import BotTurnResponse
from app.llm.prompts import build_user_context_prompt


def test_bot_turn_response_validates_1_to_3_tracks():
    payload = {
        "needs_clarification": False,
        "reply_text": "Ponte esta para agarrar vuelo en el gym:",
        "tracks": [
            {
                "artist": "Audioslave",
                "title": "Cochise",
                "friend_comment": "Ese riff del inicio te prende al instante.",
            }
        ],
        "extracted_taste_memory": "Le gusta el rock pesado para entrenar en el gym",
        "memory_polarity": "like",
        "updated_taste_summary": "Disfruta rock pesado para entrenar.",
    }
    parsed = BotTurnResponse.model_validate(payload)
    assert parsed.needs_clarification is False
    assert len(parsed.tracks) == 1
    assert parsed.tracks[0].artist == "Audioslave"


def test_bot_turn_response_rejects_more_than_3_tracks():
    payload = {
        "needs_clarification": False,
        "reply_text": "Lista larga",
        "tracks": [
            {"artist": f"A{i}", "title": f"T{i}", "friend_comment": "ok"}
            for i in range(4)
        ],
    }
    with pytest.raises(ValidationError):
        BotTurnResponse.model_validate(payload)


def test_build_user_context_prompt_includes_nlp_and_rag_sections():
    prompt = build_user_context_prompt(
        user_message="Voy al gym",
        emotion_label="joy",
        emotion_score=0.88,
        taste_summary="Rock alternativo",
        relevant_memories=["[like] Ama Audioslave"],
        recent_messages=["user: hola"],
        recent_tracks=["La Espada - Los Bunkers"],
    )
    assert "Emoción detectada: joy (confianza: 0.88)" in prompt
    assert "[like] Ama Audioslave" in prompt
    assert "La Espada - Los Bunkers" in prompt
