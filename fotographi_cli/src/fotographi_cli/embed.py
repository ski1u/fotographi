from functools import lru_cache
from time import perf_counter
start = perf_counter()

import open_clip
import torch

from PIL import Image

from .images import find_images

MODEL_NAME = "hf-hub:laion/CLIP-ViT-B-32-DataComp.XL-s13B-b90K"
print(f"Imported in: {perf_counter() - start}")

@lru_cache(maxsize=1)
def _load_model():
    model, preprocess = open_clip.create_model_from_pretrained(MODEL_NAME)
    tokenizer = open_clip.get_tokenizer(MODEL_NAME)
    # ^ breaks down text into smaller pieces, that's translated to computer-readable IDs
    model.eval()
    return model, preprocess, tokenizer

def embed_images(label: str):
    images = find_images()
    if not images: return []

    start = perf_counter()

    tensor_list = []
    model, preprocess, tokenizer = _load_model()
    print(f"Model loaded in: {perf_counter() - start}")

    start = perf_counter()
    for image in images:
        with Image.open(image) as img:
            tensor_list.append(preprocess(img)) # Convert PLI to 3D tensor: a model that understands

    print(f"Preprocessed in: {perf_counter() - start}")
    image_tensors = torch.stack(tensor_list)
    # ^ expects ONE single combined 4D tensor
    text = tokenizer([f"a photo of a {label}"])

    start = perf_counter()
    with torch.no_grad(): # Use no_grad everytime a model is ran for answers
        image_features = model.encode_image(image_tensors, normalize=True) # The model is being ran, encoded function
        text_features = model.encode_text(text, normalize=True)
        similarity = image_features @ text_features.T # .T flips the shape so it could calculate cleanly
        # [N, 512] @ [1, 512] >>> [N, 512] @ [512, 1] (use .shape to confirm if they're being multiplied cleanly)
        scores = similarity.squeeze(-1).tolist()
    print(f"Encoded in: {perf_counter() - start}")

    
    return sorted(zip(images, scores), key=lambda x: x[1], reverse=True)

# .unsqueeze(0) adds a dimension of 1
# .squeeze(-1) removes a dimension [N, 1] = [N], only when comparing one label/item
# Guess: model loading>9s, preprocess>3s, encode>5s