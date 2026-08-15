import whisper
import torch
import os

WHISPER_MODEL = os.getenv("WHISPER_MODEL","small")

_model = None

def load_model():
    global _model
    if _model is None:
        print("Loading Whisper model...")
        _model = whisper.load_model(WHISPER_MODEL)
        print("Model loaded.")
    return _model

def transcribe_chunk(chunk_path: str,translate: bool = False) -> str:
    model = load_model()
    task = "translate" if translate else "transcribe"
    result = model.transcribe(chunk_path, task=task, fp16=torch.cuda.is_available())
    return result["text"].strip()

def transcribe_all(chunks: list, language: bool = False) -> str:

    full_transcript = "" 

    for i, chunk in enumerate(chunks):
        print(f"Transcribing chunk {i + 1}/{len(chunks)}...")
        text = transcribe_chunk(chunk, translate=language)
        full_transcript += text + " "  

    print("Transcription complete.")
    return full_transcript.strip()