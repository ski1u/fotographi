from time import perf_counter
from pathlib import Path

from .helpers.images import find_images
from .helpers.embed_ import embed_images

def index(path: str = ""):
    dir = Path.cwd() / path.lstrip("/")
    images = find_images(dir)

    vectors = embed_images(images)

    return vectors