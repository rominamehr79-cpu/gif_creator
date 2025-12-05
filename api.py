import uuid
import os
import textwrap
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from typing import List, Optional

# --- Configuration ---
STATIC_IMAGES_DIR = "static_images"
STATIC_DIR = "static"
ASSETS_DIR = "assets"
IMAGE_SIZE = (250, 508)

def hex_to_rgba(hex_color: str, opacity: float = 1.0) -> tuple:
    """Converts a hex color string to an RGBA tuple."""
    hex_color = hex_color.lstrip('#')
    r, g, b = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
    return (r, g, b, int(255 * opacity))

# --- FastAPI App Initialization ---
app = FastAPI()

@app.on_event("startup")
async def startup_event():
    os.makedirs(STATIC_DIR, exist_ok=True)
    os.makedirs(ASSETS_DIR, exist_ok=True)

# --- Pydantic Model for Request Body ---
class GifRequest(BaseModel):
    ids: List[int]
    texts: Optional[List[str]] = None
    delay_seconds: Optional[float] = Field(1.5, ge=0)
    hand_speed: Optional[int] = Field(20, ge=1)

    # --- Customization Fields ---
    font_size: Optional[int] = Field(24, ge=1)
    text_color: Optional[str] = "#FFFFFF"
    bar_color: Optional[str] = "#000000"
    bar_opacity: Optional[float] = Field(0.7, ge=0, le=1)
    text_bar_height: Optional[int] = Field(50, ge=0)
    font_name: Optional[str] = "Vazirmatn-Regular.ttf"
    hand_icon_path: Optional[str] = "hand.png"
    hand_icon_size: Optional[int] = Field(62, ge=1)

def process_hand_image(path: str, width: int) -> Image.Image:
    """Loads, resizes, and prepares a hand image for animation."""
    try:
        with Image.open(path).convert("RGBA") as hand_img:
            ratio = hand_img.height / hand_img.width
            height = int(width * ratio)
            return hand_img.resize((width, height), Image.Resampling.LANCZOS)
    except FileNotFoundError:
        raise HTTPException(status_code=400, detail=f"Hand icon not found at '{path}'")

@app.post("/api/create-gif")
async def create_gif(request: GifRequest):
    if request.texts and len(request.texts) != len(request.ids):
        raise HTTPException(status_code=400, detail="The number of texts must match the number of image IDs.")

    # Load assets
    image_paths = [os.path.join(STATIC_IMAGES_DIR, f"{img_id}.jpg") for img_id in request.ids]
    font_path = os.path.join(ASSETS_DIR, request.font_name)
    hand_icon_path = os.path.join(ASSETS_DIR, request.hand_icon_path)

    try:
        images = [Image.open(path).convert("RGBA").resize(IMAGE_SIZE) for path in image_paths]
        base_font = ImageFont.truetype(font_path, request.font_size)
        hand_img = process_hand_image(hand_icon_path, request.hand_icon_size)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=f"Missing asset: {e.filename}")

    bar_color_rgba = hex_to_rgba(request.bar_color, request.bar_opacity)
    text_color_rgba = hex_to_rgba(request.text_color)

    canvas_base_width = IMAGE_SIZE[0] * 2

    # Helpers
    def wrap_text_pixelwise(text: str, font: ImageFont.FreeTypeFont, max_width: int, draw: ImageDraw.ImageDraw) -> List[str]:
        """
        Wrap text into lines that fit within max_width (pixel-based).
        Works by adding words until the line would exceed max_width.
        Returns list of lines.
        """
        words = text.split()
        lines = []
        cur = ""
        for w in words:
            candidate = (cur + " " + w).strip() if cur else w
            # measure candidate width
            try:
                bbox = draw.textbbox((0, 0), candidate, font=font, direction="rtl", language="fa")
                wpx = bbox[2] - bbox[0]
            except Exception:
                wpx = draw.textlength(candidate, font=font) if hasattr(draw, "textlength") else font.getsize(candidate)[0]

            if wpx <= max_width or not cur:
                cur = candidate
            else:
                lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
        return lines

    slides = []

    # Build slides (each slide is independent image object)
    for i, img in enumerate(images):
        # base background without bar
        bg = img.resize((canvas_base_width, IMAGE_SIZE[1]), Image.Resampling.LANCZOS).filter(ImageFilter.GaussianBlur(15))
        base_canvas = Image.new("RGBA", (canvas_base_width, IMAGE_SIZE[1]))
        base_canvas.paste(bg, (0, 0))
        xoff = (canvas_base_width - IMAGE_SIZE[0]) // 2
        base_canvas.paste(img, (xoff, 0), img)

        # default bar height (minimum)
        min_bar_unit = max(1, request.text_bar_height)
        bar_height = min_bar_unit

        if request.texts:
            text = request.texts[i].strip()
            # working draw for measurement
            tmp_draw = ImageDraw.Draw(base_canvas)

            # available width inside bar (leave small padding)
            horizontal_padding = max(8, int(canvas_base_width * 0.03))
            available_width = canvas_base_width - 2 * horizontal_padding

            # copy base font; we may shrink if not fit
            font = base_font
            # perform pixel-wise wrap
            lines = wrap_text_pixelwise(text, font, available_width, tmp_draw)

            # compute text block height
            line_spacing = 4
            def text_block_height(font_to_measure, lines_list):
                # measure each line height and add spacing
                h = 0
                for ln in lines_list:
                    try:
                        bbox = tmp_draw.textbbox((0, 0), ln, font=font_to_measure, direction="rtl", language="fa")
                        lh = bbox[3] - bbox[1]
                    except Exception:
                        lh = font_to_measure.getsize(ln)[1]
                    h += lh
                h += (len(lines_list) - 1) * line_spacing
                return h

            text_h = text_block_height(font, lines)
            bar_height = max(min_bar_unit, int(text_h + 2 * (int(request.font_size * 0.25) + 2)))  # some vertical padding

            # If bar height is too big (e.g., huge text) try reducing font size down to a limit
            max_allowed_bar = IMAGE_SIZE[1]  # don't let bar exceed image height — tweak as needed
            shrink_attempts = 0
            while bar_height > max_allowed_bar and shrink_attempts < 6:
                shrink_attempts += 1
                new_size = max(8, int(font.size * 0.9))  # shrink 10%
                font = ImageFont.truetype(font_path, new_size)
                lines = wrap_text_pixelwise(text, font, available_width, tmp_draw)
                text_h = text_block_height(font, lines)
                bar_height = max(min_bar_unit, int(text_h + 2 * (int(new_size * 0.25) + 2)))

            # Final safety clamp
            if bar_height > IMAGE_SIZE[1]:
                bar_height = IMAGE_SIZE[1]

            # Create final slide canvas with dynamic bar height
            slide_h = IMAGE_SIZE[1] + bar_height
            slide_canvas = Image.new("RGBA", (canvas_base_width, slide_h), (0, 0, 0, 0))
            slide_canvas.paste(base_canvas, (0, 0))

            draw = ImageDraw.Draw(slide_canvas)
            # draw bar area
            draw.rectangle([(0, IMAGE_SIZE[1]), (canvas_base_width, slide_h)], fill=bar_color_rgba)

            # compute text start position
            # compute width of the longest line for centering
            longest_w = 0
            line_heights = []
            for ln in lines:
                try:
                    b = draw.textbbox((0, 0), ln, font=font, direction="rtl", language="fa")
                    lw = b[2] - b[0]
                    lh = b[3] - b[1]
                except Exception:
                    lw, lh = font.getsize(ln)
                longest_w = max(longest_w, lw)
                line_heights.append(lh)

            text_block_h = sum(line_heights) + (len(lines) - 1) * line_spacing
            start_x = (canvas_base_width - longest_w) // 2
            start_y = IMAGE_SIZE[1] + (bar_height - text_block_h) // 2

            # draw lines one by one (keep RTL direction / center by using computed x)
            y = start_y
            for idx, ln in enumerate(lines):
                # compute line width for centering each line
                try:
                    b = draw.textbbox((0, 0), ln, font=font, direction="rtl", language="fa")
                    lw = b[2] - b[0]
                    lh = b[3] - b[1]
                except Exception:
                    lw, lh = font.getsize(ln)

                line_x = (canvas_base_width - lw) // 2
                draw.text((line_x, y), ln, font=font, fill=text_color_rgba, direction="rtl", language="fa", align="center")
                y += lh + line_spacing

            slides.append(slide_canvas.copy())

        else:
            slides.append(base_canvas.copy())

    # Build frames with independent images and correct heights for transitions
    frames = []
    pause_duration_ms = int(request.delay_seconds * 1000)
    swipe_speed = request.hand_speed
    frame_duration = 33

    for idx in range(len(slides)):
        curr = slides[idx]
        # add pause frames (copies)
        num_pause_frames = max(1, pause_duration_ms // frame_duration)
        for _ in range(num_pause_frames):
            frames.append(curr.copy())

        if idx < len(slides) - 1:
            nxt = slides[idx + 1]
            width = max(curr.width, nxt.width)
            height = max(curr.height, nxt.height)

            # Create a blurred background from the next slide's image for a clean transition
            next_img_base = images[idx + 1]
            transition_bg = next_img_base.resize((width, height), Image.Resampling.LANCZOS).filter(ImageFilter.GaussianBlur(15))

            # hand vertical position: near bottom
            hand_y = height - int(hand_img.height * 1.1)

            for offset in range(0, width + swipe_speed, swipe_speed):
                # Create a fresh frame with the blurred background
                f = transition_bg.copy()

                # Paste current and next slides
                f.paste(curr, (-offset, 0), curr)
                f.paste(nxt, (width - offset, 0), nxt)

                # Paste hand icon
                hand_x = width - hand_img.width - 10 - offset
                if hand_x > -hand_img.width:
                    f.paste(hand_img, (hand_x, hand_y), hand_img)

                frames.append(f)

    if not frames:
        raise HTTPException(status_code=500, detail="Failed to generate frames.")

    # Save GIF (optimize=False avoids palette artifacts)
    gif_uuid = str(uuid.uuid4())
    output_gif_path = os.path.join(STATIC_DIR, f"{gif_uuid}.gif")
    frames[0].save(
        output_gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=frame_duration,
        loop=0,
        optimize=False
    )

    return {"gif_uuid": gif_uuid}

@app.get("/")
def read_root():
    return {"message": "Welcome to the GIF Creator API!"}
