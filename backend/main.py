"""
Sentiment Analyzer — FastAPI Backend
Model: distilbert-base-uncased-finetuned-sst-2-english (HuggingFace)
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from transformers import pipeline
import time
import re
from typing import Optional

# ─── APP ──────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Sentiment Analyzer API",
    description="ML-powered sentiment analysis using DistilBERT",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── LOAD MODEL (once at startup) ─────────────────────────────────────────────

print("\n🔄 Loading DistilBERT sentiment model…")
sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english",
    return_all_scores=True,   # get scores for both POSITIVE and NEGATIVE
)
print("✅ Model loaded and ready!\n")


# ─── SCHEMAS ──────────────────────────────────────────────────────────────────

class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)

class SentimentScore(BaseModel):
    label: str
    score: float

class AnalyzeResponse(BaseModel):
    text: str
    sentiment: str            # POSITIVE | NEGATIVE | NEUTRAL
    confidence: float         # 0.0 – 1.0
    scores: list[SentimentScore]
    emoji: str
    processing_ms: float
    word_count: int
    char_count: int


# ─── HELPERS ──────────────────────────────────────────────────────────────────

def get_emoji(sentiment: str, confidence: float) -> str:
    if sentiment == "POSITIVE":
        if confidence > 0.95: return "🤩"
        if confidence > 0.80: return "😄"
        return "🙂"
    elif sentiment == "NEGATIVE":
        if confidence > 0.95: return "😡"
        if confidence > 0.80: return "😞"
        return "😕"
    return "😐"

def determine_sentiment(scores: list) -> tuple[str, float]:
    """Map raw model scores to sentiment + confidence."""
    score_map = {s["label"]: s["score"] for s in scores}
    pos = score_map.get("POSITIVE", 0)
    neg = score_map.get("NEGATIVE", 0)

    # Neutral zone: both scores are close to 0.5
    if abs(pos - neg) < 0.15:
        return "NEUTRAL", max(pos, neg)

    if pos > neg:
        return "POSITIVE", pos
    return "NEGATIVE", neg


# ─── ROUTES ───────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {
        "service": "Sentiment Analyzer API",
        "status": "online",
        "model": "distilbert-base-uncased-finetuned-sst-2-english",
        "docs": "/docs",
    }

@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": sentiment_pipeline is not None}


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Text cannot be empty.")

    start = time.perf_counter()

    # Run inference
    raw = sentiment_pipeline(text[:512])[0]   # DistilBERT max 512 tokens
    scores = [SentimentScore(label=s["label"], score=round(s["score"], 6)) for s in raw]

    sentiment, confidence = determine_sentiment(raw)
    elapsed_ms = (time.perf_counter() - start) * 1000

    return AnalyzeResponse(
        text=text,
        sentiment=sentiment,
        confidence=round(confidence, 6),
        scores=scores,
        emoji=get_emoji(sentiment, confidence),
        processing_ms=round(elapsed_ms, 2),
        word_count=len(text.split()),
        char_count=len(text),
    )


@app.post("/analyze/batch")
def analyze_batch(texts: list[str]):
    """Analyze up to 10 texts at once."""
    if len(texts) > 10:
        raise HTTPException(status_code=400, detail="Max 10 texts per batch.")
    results = []
    for text in texts:
        text = text.strip()
        if not text:
            continue
        raw = sentiment_pipeline(text[:512])[0]
        sentiment, confidence = determine_sentiment(raw)
        results.append({
            "text": text[:80] + ("…" if len(text) > 80 else ""),
            "sentiment": sentiment,
            "confidence": round(confidence, 4),
            "emoji": get_emoji(sentiment, confidence),
        })
    return {"results": results, "count": len(results)}


# ─── ENTRY POINT ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting Sentiment Analyzer API at http://localhost:8000")
    print("📖 Swagger docs at    http://localhost:8000/docs")
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
