import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, HTTPException, Request
from telegram import Update
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    MessageHandler,
    filters,
)

from app.bot.handlers import BotOrchestrator
from app.config import get_settings
from app.db.session import create_engine_and_sessionmaker, init_db
from app.llm.gemini_service import GeminiMusicBrain
from app.music.verifier import MusicVerifier
from app.nlp.analyzer import HybridNLPAnalyzer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Inicializa BD, modelos PLN locales, verificador Spotify y Webhook de Telegram."""
    settings = get_settings()

    engine, session_factory = create_engine_and_sessionmaker()
    await init_db(engine)

    nlp_analyzer = HybridNLPAnalyzer()
    nlp_analyzer.load()

    music_verifier = MusicVerifier()
    llm_brain = GeminiMusicBrain()
    orchestrator = BotOrchestrator(
        session_factory=session_factory,
        nlp_analyzer=nlp_analyzer,
        music_verifier=music_verifier,
        llm_brain=llm_brain,
    )

    if not settings.telegram_bot_token:
        raise RuntimeError("Falta TELEGRAM_BOT_TOKEN en el archivo .env")

    ptb_app = (
        Application.builder()
        .token(settings.telegram_bot_token)
        .updater(None)
        .build()
    )
    ptb_app.add_handler(CommandHandler("start", orchestrator.handle_start))
    ptb_app.add_handler(CommandHandler(["ayuda", "help"], orchestrator.handle_help))
    ptb_app.add_handler(CommandHandler("perfil", orchestrator.handle_profile))
    ptb_app.add_handler(CommandHandler("adios", orchestrator.handle_farewell))
    ptb_app.add_handler(
        MessageHandler(filters.TEXT & ~filters.COMMAND, orchestrator.handle_text_message)
    )
    ptb_app.add_handler(
        MessageHandler(~filters.TEXT & ~filters.COMMAND, orchestrator.handle_non_text_message)
    )
    ptb_app.add_handler(CallbackQueryHandler(orchestrator.handle_callback_query))

    await ptb_app.initialize()
    await ptb_app.start()

    if settings.webhook_base_url:
        webhook_url = f"{settings.webhook_base_url.rstrip('/')}/telegram/webhook"
        await ptb_app.bot.set_webhook(
            url=webhook_url,
            secret_token=settings.telegram_webhook_secret,
        )
        logger.info("Webhook registrado en Telegram: %s", webhook_url)
    else:
        logger.warning(
            "WEBHOOK_BASE_URL no configurado; registra el webhook manualmente o define la variable."
        )

    app.state.ptb_app = ptb_app
    app.state.nlp_analyzer = nlp_analyzer
    app.state.music_verifier = music_verifier
    app.state.engine = engine

    try:
        yield
    finally:
        await ptb_app.stop()
        await ptb_app.shutdown()
        await music_verifier.close()
        await engine.dispose()


app = FastAPI(title="Bot Melómano PLN Híbrido", lifespan=lifespan)


@app.get("/health")
async def health_check(request: Request) -> dict:
    """Verifica el estado del servidor y los modelos PLN."""
    nlp: HybridNLPAnalyzer = request.app.state.nlp_analyzer
    return {
        "status": "ok",
        "nlp_models_loaded": nlp.is_loaded,
    }


@app.post("/telegram/webhook")
async def telegram_webhook(
    request: Request,
    x_telegram_bot_api_secret_token: str = Header(default=""),
) -> dict:
    """Endpoint receptor de actualizaciones de Telegram vía Webhook."""
    settings = get_settings()
    if (
        settings.telegram_webhook_secret
        and x_telegram_bot_api_secret_token != settings.telegram_webhook_secret
    ):
        raise HTTPException(status_code=403, detail="Secret token inválido")

    ptb_app: Application = request.app.state.ptb_app
    payload = await request.json()
    update = Update.de_json(payload, ptb_app.bot)
    await ptb_app.process_update(update)
    return {"ok": True}
