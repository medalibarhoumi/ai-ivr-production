import whisper
import requests
import re
import logging
from pathlib import Path
from typing import Literal, Dict

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Load Whisper model once when the module is imported
model = whisper.load_model("base")

def transcribe_audio(audio_path: str) -> str:
    """Transcribe audio file using Whisper and return cleaned text."""
    audio_path = Path(audio_path)
    if not audio_path.exists():
        logger.error(f"Audio file not found: {audio_path}")
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    logger.info(f"Transcribing audio: {audio_path}")
    
    try:
        result = model.transcribe(str(audio_path), fp16=False)  # fp16=False for CPU
        text = result["text"].strip()
        
        # Clean text: remove punctuation and lower case
        clean_text = re.sub(r'[^\w\s]', '', text).lower()
        
        logger.info(f"Transcribed text: {clean_text}")
        return clean_text
    except Exception as e:
        logger.error(f"Whisper transcription failed: {e}")
        raise

def classify_intent(text: str) -> Literal["technical", "billing", "other"]:
    """Send text to Ollama Mistral and return classified intent."""
    if not text or text.strip() == "":
        logger.warning("Empty text received for classification")
        return "other"

    prompt = f"""
You are a customer support classifier.
Classify the following customer request into **exactly one word**: technical, billing, or other.

Rules:
- technical = internet issues, connection problems, hardware, software, login, slow speed, etc.
- billing   = payment, invoice, bill, facture, price, subscription, cancel, refund, etc.
- other     = everything else

Customer request: {text}

Answer with only one word (technical, billing or other):
"""

    logger.info(f"Sending to Ollama for classification: {text[:80]}...")

    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "mistral",
                "prompt": prompt,
                "stream": False,
                "temperature": 0.0
            },
            timeout=30
        )
        response.raise_for_status()

        result = response.json()["response"].strip().lower()

        if "technical" in result:
            intent: Literal["technical", "billing", "other"] = "technical"
        elif "billing" in result:
            intent: Literal["technical", "billing", "other"] = "billing"
        else:
            intent: Literal["technical", "billing", "other"] = "other"

        logger.info(f"Classified intent: {intent}")
        return intent

    except requests.exceptions.RequestException as e:
        logger.error(f"Ollama request failed: {e}")
        return "other"  # safe fallback
    except Exception as e:
        logger.error(f"Classification error: {e}")
        return "other"

# For testing when running the file directly
if __name__ == "__main__":
    audio_files = ["audio/test1.wav", "audio/test2.wav"]
    
    for audio_path in audio_files:
        if Path(audio_path).exists():
            text = transcribe_audio(audio_path)
            intent = classify_intent(text)
            print(f"\nProcessed: {audio_path}")
            print(f"Text     : {text}")
            print(f"Intent   : {intent}")
            
            # Log to file
            with open("logs.txt", "a", encoding="utf-8") as f:
                f.write(f"{text} → {intent}\n")
        else:
            print(f"Warning: {audio_path} not found")
