from pathlib import Path
from time import perf_counter
from typing import cast

import numpy as np
import torch

from .helpers.load_model import _load_model


def search(query: str):
    if not query: return

    start = perf_counter()
    with np.load("index.npz") as data:
        print(f"Index loaded in: {perf_counter() - start}")
        
        model, _, tokenizer, device = _load_model()
        images, vectors = data["images"], data["vectors"]

        text = cast(torch.Tensor, tokenizer([f"a photo of a {query}"])).to(device)

        start = perf_counter()
        with torch.no_grad():
            text_features = model.encode_text(text, normalize=True).cpu().numpy()
            similarity = torch.from_numpy(vectors) @ text_features.T
            scores = similarity.squeeze(-1).tolist()
        print(f"Searched in: {perf_counter() - start}")

        return sorted(zip([Path(img).name for img in images], scores), key=lambda x: x[1], reverse=True)