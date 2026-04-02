from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import requests
import logging
from typing import Literal

# Setup professional logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

app = FastAPI(title="AI-IVR Classifier", version="0.1.0")

class RequestModel(BaseModel):
    text: str

@app.post("/analyze", response_model=dict[str, Literal["technical", "billing", "other"]])
def analyze(req: RequestModel):
    logger.info(f"Received classification request: {req.text[:100]}...")

    prompt = f"""
    Classify this customer request into ONE word only: technical, billing, or other.
    Answer with just one word, nothing else.

    Text: {req.text}
    """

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

        logger.info(f"Classified as: {intent}")
        return {"intent": intent}

    except requests.exceptions.RequestException as e:
        logger.error(f"Ollama request failed: {e}")
        raise HTTPException(status_code=503, detail="Ollama service unavailable")
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        raise HTTPException(status_code=500, detail="Classification failed")
