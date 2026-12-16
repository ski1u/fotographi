from pathlib import Path

def find_images(path: str = ""):
    imgPath = path if path else Path.cwd() # Minor error: if the user does use the find_images CLI independently, Path.cwd() / path
    return [f for f in imgPath.iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg") and f.is_file()]