# 💬 Sentiment Analyzer — ML Deployment Project
**DistilBERT · FastAPI · React · Vite**

---

## Architecture

```
React Frontend (port 3000)
       │  POST /analyze { text }
       ▼
FastAPI Backend (port 8000)
       │  pipeline("sentiment-analysis")
       ▼
DistilBERT (HuggingFace Transformers)
  distilbert-base-uncased-finetuned-sst-2-english
```

---

## Quick Start

### Terminal 1 — Backend
```bash
cd backend
pip install -r requirements.txt
python main.py
# → http://localhost:8000
# → Swagger docs: http://localhost:8000/docs
```

### Terminal 2 — Frontend
```bash
cd frontend
npm install
npm run dev
# → http://localhost:3000
```

---

## API Endpoints

| Method | Route | Description |
|--------|-------|-------------|
| GET  | `/`          | API info |
| GET  | `/health`    | Health check |
| POST | `/analyze`   | Analyze single text |
| POST | `/analyze/batch` | Analyze up to 10 texts |

### POST /analyze
```json
// Request
{ "text": "I love this product!" }

// Response
{
  "text": "I love this product!",
  "sentiment": "POSITIVE",
  "confidence": 0.9998,
  "scores": [
    { "label": "POSITIVE", "score": 0.9998 },
    { "label": "NEGATIVE", "score": 0.0002 }
  ],
  "emoji": "🤩",
  "processing_ms": 42.3,
  "word_count": 4,
  "char_count": 20
}
```

### POST /analyze/batch
```json
// Request
["Great product!", "Terrible experience", "It's okay"]

// Response
{
  "results": [
    { "text": "Great product!", "sentiment": "POSITIVE", "confidence": 0.9994, "emoji": "😄" },
    ...
  ],
  "count": 3
}
```

---

## Features
- ⚡ DistilBERT inference (~40–80ms on CPU)
- 📊 Confidence scores for both classes
- 🎯 Neutral detection (when scores are close)
- 📝 Batch analysis endpoint
- 🔄 Analysis history in the UI
- 🎨 Animated sentiment gauge + confidence bars

---

## Project Structure
```
sentiment_app/
├── backend/
│   ├── main.py          # FastAPI app + DistilBERT
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── App.jsx      # Main React component
│   │   └── main.jsx     # Entry point
│   ├── index.html
│   ├── vite.config.js
│   └── package.json
└── README.md
```

---

## Deploying to Production

### Docker (backend)
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY main.py .
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### Render / Railway (free hosting)
1. Push to GitHub
2. Connect repo to Render
3. Set start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`

### Frontend → Vercel / Netlify
```bash
npm run build   # creates dist/
# Deploy dist/ to Vercel or Netlify
```
