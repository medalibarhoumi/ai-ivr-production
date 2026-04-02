from fastapi import FastAPI
from pydantic import BaseModel
import requests

app = FastAPI()

class RequestModel(BaseModel):
    text: str

@app.post("/analyze")
def analyze(req: RequestModel):
    prompt = f"""
    Classify this customer request into one word only:
    technical, billing, or other.

    Text: {req.text}
    """

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "mistral",
            "prompt": prompt,
            "stream": False
        }
    )

    result = response.json()["response"]

text = result["text"].strip().lower()

print(text)