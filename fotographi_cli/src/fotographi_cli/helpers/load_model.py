from functools import lru_cache
from time import perf_counter
start = perf_counter()

import open_clip
import torch

MODEL_NAME = "hf-hub:laion/CLIP-ViT-B-32-DataComp.XL-s13B-b90K"
device = (
    "cuda"
    if torch.cuda.is_available()
    else "mps" if torch.mps.is_available() else "cpu"
)

print(f"Imported in: {perf_counter() - start}")

@lru_cache(maxsize=1)
def _load_model():
    start = perf_counter()
    model, preprocess = open_clip.create_model_from_pretrained(MODEL_NAME, device=device)
    tokenizer = open_clip.get_tokenizer(MODEL_NAME)
    # ^ breaks down text into smaller pieces, that's translated to computer-readable IDs
    model.eval()

    print(f"Model loaded in {perf_counter() - start}")
    return model, preprocess, tokenizer, device