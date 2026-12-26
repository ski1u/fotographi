from pathlib import PosixPath
from time import perf_counter

from .load_model import _load_model
import torch

from PIL import Image

def embed_images(images: list[PosixPath] = []): # Edge case: only 1 image
    if not images: return [] # throw an error, no images found

    model, preprocess, _, device = _load_model()
    tensor_list = []

    start = perf_counter()
    for image in images:
        with Image.open(image) as img:
            tensor_list.append(preprocess(img))

    print(f"Preprocessed in: {perf_counter() - start}")
    image_tensors = torch.stack(tensor_list).to(device)

    start = perf_counter()
    with torch.no_grad():
        image_features = model.encode_image(image_tensors, normalize=True)
    print(f"Encoded in: {perf_counter() - start}")

    return list(zip([str(img) for img in images], image_features.cpu().numpy())) # [(image_0, image_vector_0)]
    # shape = [N, 512]
    # N = # of images in folder