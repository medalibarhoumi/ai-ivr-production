import whisper
import requests
import re

# Load Whisper model
model = whisper.load_model("base")

# List your audio files
audio_files = ["audio/test1.wav","audio/test2.wav"]

# 3. Loop through each file
for audio_path in audio_files:
    print(f"\nProcessing: {audio_path}")

    # Transcribe
    result = model.transcribe(audio_path)
    text = result["text"].strip().lower()
    text = re.sub(r'[^\w\s]', '', text)
    print(f"Transcribed: {text}")

    # Send to Ollama
    prompt = f"""
    Classify this request into ONE word only:
    technical, billing, or other.

    Text: {text}
    """
    
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "mistral",
            "prompt": prompt,
            "stream": False
        }
    )

    intent = response.json()["response"].strip().lower()

    if "technical" in intent:
        intent = "technical"
    elif "billing" in intent:
        intent = "billing"
    else:
        intent = "other"

    print(f"Detected intent: {intent}")

    with open("logs.txt", "a") as f:
        f.write(f"{text} → {intent}\n")