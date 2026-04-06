# Floor Visualizer — Backend

A FastAPI backend that applies AI-powered marble floor visualisation to kitchen photos.

---

## How it works

```
User uploads photo
       ↓
POST /visualize/upload
       ↓
[AI Mode]  SAM segments floor area → Stable Diffusion inpaints marble
[Demo Mode] Simple PIL overlay (no API key needed)
       ↓
Returns before + after base64 images
```

---

## Quick Start

### 1. Install dependencies

```bash
cd backend
pip install -r requirements.txt
```

### 2. Set your Replicate API key (optional — for real AI)

```bash
cp .env.example .env
# Edit .env and add your REPLICATE_API_TOKEN
# Get a free token at: https://replicate.com/account/api-tokens
```

> **Without a token**: the server still works using a simple image overlay (demo mode).

### 3. Run the server

```bash
uvicorn main:app --reload --port 8000
```

Server starts at: `http://localhost:8000`

---

## API Endpoints

### `GET /health`
Check if the server is running and Replicate is configured.

```json
{ "status": "ok", "replicate_configured": true }
```

---

### `POST /visualize` — JSON body
```json
{
  "image_base64": "<base64 string>",
  "color": "White",
  "finish": "Polished"
}
```

**color**: `White` | `Grey` | `Beige`
**finish**: `Polished` | `Matte` | `Rough`

**Response:**
```json
{
  "before_base64": "...",
  "after_base64": "...",
  "product_name": "Marble Pro Elite",
  "color": "White",
  "finish": "Polished",
  "price_per_m2": 120
}
```

---

### `POST /visualize/upload` — multipart form
```
file=<image file>
color=White
finish=Polished
```
Same response as above.

---

### `GET /products`
Returns available products, colours, finishes and prices.

---

## Frontend

Open `frontend/index.html` in your browser.

Make sure `API_BASE` in the HTML points to your server:
```js
const API_BASE = "http://localhost:8000"; // or your deployed URL
```

---

## AI Mode vs Demo Mode

| | Demo Mode | AI Mode |
|---|---|---|
| Requires API key | No | Yes (Replicate) |
| Floor detection | Bottom 50% of image | SAM — precise segmentation |
| Texture application | PIL colour overlay | Stable Diffusion inpainting |
| Cost per image | Free | ~$0.02–0.05 |
| Quality | Good for demos | Photorealistic |

---

## Deploy to production

### Option A — Railway / Render / Fly.io
```bash
# Set environment variable:
REPLICATE_API_TOKEN=your_token_here
```
Then deploy the `/backend` folder.

### Option B — Docker
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY main.py .
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

---

## Project structure

```
floor-visualizer/
├── backend/
│   ├── main.py           ← FastAPI server (all logic here)
│   ├── requirements.txt  ← Python dependencies
│   └── .env.example      ← Environment variable template
└── frontend/
    └── index.html        ← Simple frontend that calls the API
```
