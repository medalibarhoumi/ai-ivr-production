# AI-IVR Production

Modern AI Voice Customer Support System  
**Whisper Transcription + Mistral (Ollama) Intent Classification + FastAPI**

## Features
- Real-time audio transcription
- Automatic intent detection (technical / billing / other)
- Production-ready FastAPI backend
- Ready for Asterisk AGI integration

## How to run

```bash
docker compose up --build
```

## Project Structure
- `app/` → FastAPI code
- `pipeline/` → Whisper + LLM classification
- `core/` → Logging and config

## Status
Phase 0 of AI Engineer Career Roadmap
