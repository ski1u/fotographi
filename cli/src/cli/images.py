from pathlib import Path

def findImages(path: str):
    """Finds all image files and returns out their detail of a given folder path."""
    imgPath = Path.home() / "Desktop" / path
    return [f for f in imgPath.iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg") and f.is_file()]