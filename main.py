"""
Floor Visualizer Backend
FastAPI server for AI-powered floor replacement using Replicate (SAM + Stable Diffusion)
"""

import os
import io
import base64
import httpx
import asyncio
from pathlib import Path
from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from PIL import Image
import replicate

app = FastAPI(title="Floor Visualizer API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Change to your frontend URL in production
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Config ──────────────────────────────────────────────────────────────────

REPLICATE_API_TOKEN = os.environ.get("REPLICATE_API_TOKEN", "")

# Marble texture prompts per color/finish combination
MARBLE_PROMPTS = {
    ("White", "Polished"): "white polished marble floor tiles, glossy surface, subtle grey veins, photorealistic, interior design",
    ("White", "Matte"):    "white matte marble floor tiles, soft surface, subtle grey veins, photorealistic, interior design",
    ("White", "Rough"):    "white textured marble floor tiles, rough stone surface, grey veins, photorealistic, interior design",
    ("Grey",  "Polished"): "grey polished marble floor, glossy surface, dark veins, photorealistic, interior design",
    ("Grey",  "Matte"):    "grey matte marble floor tiles, soft surface, dark veins, photorealistic, interior design",
    ("Grey",  "Rough"):    "grey rough stone marble floor, textured surface, dark veins, photorealistic, interior design",
    ("Beige", "Polished"): "beige polished travertine marble floor, warm tones, glossy, photorealistic, interior design",
    ("Beige", "Matte"):    "beige matte travertine floor tiles, warm sandy tones, photorealistic, interior design",
    ("Beige", "Rough"):    "beige rough travertine stone floor, warm textured surface, photorealistic, interior design",
}

PRICES = {
    "White": 120,
    "Grey":  105,
    "Beige":  95,
}


# ─── Models ──────────────────────────────────────────────────────────────────

class VisualizeRequest(BaseModel):
    image_base64: str      # base64-encoded image (no data URI prefix)
    color: str = "White"   # White | Grey | Beige
    finish: str = "Polished"  # Polished | Matte | Rough


class VisualizeResponse(BaseModel):
    before_base64: str
    after_base64: str
    product_name: str
    color: str
    finish: str
    price_per_m2: int


# ─── Helpers ─────────────────────────────────────────────────────────────────

def decode_image(b64: str) -> Image.Image:
    """Decode base64 string to PIL Image."""
    # Strip data URI prefix if present
    if "," in b64:
        b64 = b64.split(",", 1)[1]
    data = base64.b64decode(b64)
    return Image.open(io.BytesIO(data)).convert("RGB")


def encode_image(img: Image.Image, fmt: str = "JPEG") -> str:
    """Encode PIL Image to base64 string."""
    buf = io.BytesIO()
    img.save(buf, format=fmt, quality=90)
    return base64.b64encode(buf.getvalue()).decode()


def image_to_bytes(img: Image.Image, fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


async def segment_floor_with_sam(image: Image.Image) -> Image.Image:
    """
    Use Replicate's SAM (Segment Anything) to detect and mask the floor.
    Returns a binary mask image (white = floor, black = non-floor).
    """
    if not REPLICATE_API_TOKEN:
        raise HTTPException(status_code=500, detail="REPLICATE_API_TOKEN not set")

    img_bytes = image_to_bytes(image, "PNG")
    img_b64 = base64.b64encode(img_bytes).decode()
    data_uri = f"data:image/png;base64,{img_b64}"

    # SAM model on Replicate - segments everything, we pick the floor segment
    output = await asyncio.to_thread(
        replicate.run,
        "meta/sam-2:latest",
        input={
            "image": data_uri,
            "multimask_output": True,
            "output_type": "png",
            # Point prompt at the bottom-center (likely floor area)
            "point_coords": [[image.width // 2, int(image.height * 0.85)]],
            "point_labels": [1],
        }
    )

    # Output is a list of mask image URLs; use the first (highest confidence)
    mask_url = output[0] if isinstance(output, list) else output
    async with httpx.AsyncClient() as client:
        resp = await client.get(mask_url)
        resp.raise_for_status()

    mask = Image.open(io.BytesIO(resp.content)).convert("L")
    return mask.resize(image.size)


async def inpaint_floor(
    original: Image.Image,
    mask: Image.Image,
    prompt: str,
) -> Image.Image:
    """
    Use Stable Diffusion inpainting on Replicate to replace the masked floor area.
    """
    orig_bytes = image_to_bytes(original, "PNG")
    mask_bytes = image_to_bytes(mask, "PNG")

    orig_b64 = f"data:image/png;base64,{base64.b64encode(orig_bytes).decode()}"
    mask_b64 = f"data:image/png;base64,{base64.b64encode(mask_bytes).decode()}"

    output = await asyncio.to_thread(
        replicate.run,
        "stability-ai/stable-diffusion-inpainting:latest",
        input={
            "image": orig_b64,
            "mask": mask_b64,
            "prompt": prompt,
            "negative_prompt": "carpet, wood, tiles, dirty, broken, ugly, blurry",
            "num_inference_steps": 25,
            "guidance_scale": 7.5,
            "strength": 0.85,
        }
    )

    result_url = output[0] if isinstance(output, list) else output
    async with httpx.AsyncClient() as client:
        resp = await client.get(result_url)
        resp.raise_for_status()

    return Image.open(io.BytesIO(resp.content)).convert("RGB")


def simple_floor_overlay(
    image: Image.Image,
    color: str,
    finish: str,
) -> Image.Image:
    """
    Fallback: Simple canvas-based floor overlay (no AI, no API key needed).
    Blends a marble-colored tint over the bottom portion of the image.
    """
    from PIL import ImageDraw, ImageFilter
    import random

    result = image.copy().convert("RGBA")
    w, h = result.size
    floor_y = int(h * 0.52)

    COLOR_MAP = {
        "White": (240, 238, 232),
        "Grey":  (180, 178, 175),
        "Beige": (225, 210, 185),
    }
    OPACITY_MAP = {"Polished": 140, "Matte": 180, "Rough": 210}

    base_rgb = COLOR_MAP.get(color, (240, 238, 232))
    opacity = OPACITY_MAP.get(finish, 140)

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Base marble fill
    draw.rectangle([0, floor_y, w, h], fill=(*base_rgb, opacity))

    # Draw veins
    rng = random.Random(42)
    vein_color = tuple(max(0, c - 55) for c in base_rgb)
    for _ in range(12):
        x = rng.randint(0, w)
        points = [(x, floor_y)]
        cx = x
        for y in range(floor_y, h, 25):
            cx += rng.randint(-25, 25)
            points.append((cx, y))
        draw.line(points, fill=(*vein_color, 45), width=rng.randint(1, 3))

    # Polished shine
    if finish == "Polished":
        shine = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        shine_draw = ImageDraw.Draw(shine)
        shine_draw.rectangle([0, floor_y, w // 2, h], fill=(255, 255, 255, 30))
        overlay = Image.alpha_composite(overlay, shine)

    result = Image.alpha_composite(result, overlay)
    return result.convert("RGB")


# ─── Routes ──────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "replicate_configured": bool(REPLICATE_API_TOKEN)}


@app.post("/visualize", response_model=VisualizeResponse)
async def visualize(req: VisualizeRequest):
    """
    Main endpoint: takes a kitchen image + floor options, returns before/after.

    Modes:
      - If REPLICATE_API_TOKEN is set → uses SAM segmentation + SD inpainting (AI mode)
      - Otherwise → uses simple overlay fallback (demo mode)
    """
    try:
        original = decode_image(req.image_base64)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image data")

    color = req.color if req.color in PRICES else "White"
    finish = req.finish if req.finish in ("Polished", "Matte", "Rough") else "Polished"

    before_b64 = encode_image(original)

    if REPLICATE_API_TOKEN:
        # ── AI Mode ──────────────────────────────────────────────────────────
        try:
            mask = await segment_floor_with_sam(original)
            prompt = MARBLE_PROMPTS.get((color, finish), MARBLE_PROMPTS[("White", "Polished")])
            result_img = await inpaint_floor(original, mask, prompt)
        except Exception as e:
            # Gracefully fall back to overlay on any Replicate error
            print(f"[WARN] Replicate failed ({e}), falling back to overlay")
            result_img = simple_floor_overlay(original, color, finish)
    else:
        # ── Demo / Fallback Mode ──────────────────────────────────────────────
        result_img = simple_floor_overlay(original, color, finish)

    after_b64 = encode_image(result_img)

    return VisualizeResponse(
        before_base64=before_b64,
        after_base64=after_b64,
        product_name="Marble Pro Elite",
        color=color,
        finish=finish,
        price_per_m2=PRICES[color],
    )


@app.post("/visualize/upload")
async def visualize_upload(
    file: UploadFile = File(...),
    color: str = Form("White"),
    finish: str = Form("Polished"),
):
    """
    Alternative endpoint that accepts multipart file upload instead of base64.
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    raw = await file.read()
    b64 = base64.b64encode(raw).decode()
    req = VisualizeRequest(image_base64=b64, color=color, finish=finish)
    return await visualize(req)


@app.get("/products")
async def get_products():
    """Return available products, colors, finishes, and prices."""
    return {
        "products": [
            {
                "id": "marble-pro-elite",
                "name": "Marble Pro Elite",
                "colors": [
                    {"name": "White", "price_per_m2": 120, "hex": "#F0EEE8"},
                    {"name": "Grey",  "price_per_m2": 105, "hex": "#B4B2AF"},
                    {"name": "Beige", "price_per_m2":  95, "hex": "#E1D2B9"},
                ],
                "finishes": ["Polished", "Matte", "Rough"],
            }
        ]
    }
