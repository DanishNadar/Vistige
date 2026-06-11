from pathlib import Path
from PIL import Image


def load_image(path: str) -> Image.Image:
    img = Image.open(path)
    return img.convert("RGB")


def resize_for_generation(image: Image.Image, max_size: int) -> Image.Image:
    w, h = image.size
    scale = min(max_size / w, max_size / h, 1.0)
    new_w = int(w * scale)
    new_h = int(h * scale)
    # Round down to nearest multiple of 8
    new_w = (new_w // 8) * 8
    new_h = (new_h // 8) * 8
    new_w = max(new_w, 8)
    new_h = max(new_h, 8)
    if (new_w, new_h) == (w, h):
        return image
    return image.resize((new_w, new_h), Image.LANCZOS)


def save_image(image: Image.Image, output_path: str) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fmt = "PNG" if path.suffix.lower() == ".png" else "JPEG"
    image.save(str(path), format=fmt)
