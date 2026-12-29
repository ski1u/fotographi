from time import perf_counter

import numpy as np

from .helpers.embed import embed_images
from .helpers.images import find_images


def index(path: str = ""):
    images = find_images(path)
    if not images:
        print("No changes.")
        return

    vectors = embed_images(images)
    start = perf_counter()

    np.savez("index", images=[v[0] for v in vectors], vectors=[v[1] for v in vectors])
    print(f"Indexed in: {perf_counter() - start}")