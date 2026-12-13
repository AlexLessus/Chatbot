# Melómano Bot — Chatbot Musical de Telegram con PLN Híbrido

Proyecto académico para la asignatura de **Procesamiento de Lenguaje Natural (9no semestre)**.

## 1. Propósito y Alcance

- **Propósito:** Brindar recomendaciones musicales personalizadas y empáticas mediante una conversación natural en Telegram, simulando a un amigo melómano con criterio musical en lugar de un asistente robótico que arroja listas genéricas.
- **Usuarios objetivo:** Personas que buscan descubrir música acorde a su estado de ánimo o actividad cotidiana (ej. entrenar, manejar de noche, estudiar, relajarse) sin llenar formularios iniciales.
- **Tareas principales:**
  1. Detectar el estado emocional del mensaje en español mediante un modelo Transformer local.
  2. Recuperar memorias semánticas de gustos y rechazos previos mediante similitud vectorial (`pgvector`).
  3. Recomendar de **1 a 3 canciones máximo** con contexto personalizado (evitando clichés y repeticiones).
  4. Verificar la existencia real de cada canción en **Spotify Web API** y entregar enlace oficial, carátula.
  5. Aprender progresivamente de la conversación y de los botones de retroalimentación (`🔥 Me Gustó`, `👎 No es mi vibe`, `🎲 Otra más`).
- **Canal:** Telegram Bot API (modo Webhook sobre HTTPS).
- **Límites (fuera de alcance en v1):**
  - Solo procesa mensajes de texto (notas de voz, imágenes y stickers reciben un aviso amable indicando el límite).
  - No descarga ni envía archivos MP3 completos (únicamente previews de 30s cuando están disponibles y enlaces a Spotify).
  - No responde consultas ajenas a la música (programación, tareas escolares, clima, etc.), redirigiendo amablemente a su función principal.

---

## 2. Plataforma, Arquitectura y Justificación Técnica

| Componente | Tecnología | Justificación |
|---|---|---|
| **Canal e Interfaz** | `python-telegram-bot` v21+ (Webhook) + **FastAPI** | Telegram permite botones inline interactivos, reproducción nativa de clips de audio y vista previa de enlaces. FastAPI ofrece un servidor asíncrono ligero con endpoint `/health` y validación de `secret_token`. |
| **PLN Local (Emociones)** | `pysentimiento/robertuito-emotion-analysis` | Modelo Transformer entrenado específicamente para español que clasifica emociones (`joy`, `sadness`, `anger`, `fear`, `surprise`, `disgust`, `others`) antes de consultar al LLM. |
| **PLN Local (Embeddings)** | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | Genera vectores L2-normalizados de **384 dimensiones** para representar gustos y contextos musicales en español/inglés. |
| **Memoria Vectorial (RAG)** | **PostgreSQL + `pgvector`** (alojado en **Supabase**) | Almacena el perfil del usuario, historial de mensajes, historial de canciones recomendadas y memorias semánticas consultadas por distancia coseno (`<=>`). |
| **Cerebro Conversacional** | **Google Gemini (`gemini-3.5-flash-lite`)** | Soporta *Structured Outputs* (JSON validado con Pydantic) para separar el texto conversacional de las canciones candidatas y memorias extraídas. |
| **Capa Anti-Alucinaciones** | **Spotify Web API** + fallback **Deezer / iTunes API** | Garantiza que toda canción recomendada exista realmente en Spotify, obteniendo enlace oficial y carátula. |

---

## 3. Flujo de Conversación

1. **Bienvenida (`/start`):** Saludo cercano sin formularios, presentando comandos disponibles.
2. **Orientación (`/ayuda` o `/help`):** Explica capacidades, ejemplos de mensajes y límites del bot.
3. **Manejo de ambigüedades:** Ante mensajes vagos (ej. *"ando bajoneado"*), el bot valida la emoción detectada y pregunta el enfoque deseado antes de recomendar.
4. **Recomendación verificada + transiciones:** Entrega 1–3 canciones verificadas con botones inline (`🔥 Me Gustó`, `👎 No es mi vibe`, `🎲 Otra más`) y comando `/perfil` para inspeccionar la memoria aprendida.
5. **Fuera de alcance / no-texto:** Redirige sin bloquearse ni inventar respuestas.
6. **Cierre (`/adios` o despedida natural):** Despedida cordial invitando al usuario a regresar.

---
