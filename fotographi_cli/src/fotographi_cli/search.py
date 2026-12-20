from time import perf_counter

import numpy as np

def search(query: str):
    if not query: return

    start = perf_counter()
    with np.load("index.npz") as data:
        print(f"Index loaded in: {perf_counter() - start}")
        
        image_names, vectors = data["names"], data["vectors"]
        print(image_names, vectors)

        data.close()