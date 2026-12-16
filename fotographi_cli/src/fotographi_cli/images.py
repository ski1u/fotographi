from pathlib import Path

def find_images():
    imgPath = Path.cwd()
    return [f for f in imgPath.iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg") and f.is_file()]