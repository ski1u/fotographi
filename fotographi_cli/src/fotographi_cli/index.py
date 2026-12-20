from time import perf_counter
from pathlib import Path

import numpy as np

from .helpers.images import find_images
from .helpers.embed_ import embed_images

def index(path: str = ""):
    dir = Path.cwd() / path.lstrip("/")
    images = find_images(dir)

    vectors = embed_images(images)
    start = perf_counter()

    np.savez("index", names=[v[0] for v in vectors], vectors=[v[1] for v in vectors])
    print(f"Indexed in: {perf_counter() - start}")

    # return vectors