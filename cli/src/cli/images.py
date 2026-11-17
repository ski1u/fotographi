from pathlib import Path

from PIL import Image, UnidentifiedImageError


def findImages(path: str):
    """Finds all image files and lists out their detail of a given folder path."""
    imgPath = Path.home() / "Desktop" / path
    imageFiles = [f for f in imgPath.iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg") and f.is_file()]
    res = []

    for image in imageFiles:
        try:
            with Image.open(image) as img:
                res.append({
                    "name": image.name,
                    "details": (img.format, img.size, img.mode)
                })
        except (UnidentifiedImageError, OSError):
            continue
    return res