import open_clip
import torch

from PIL import Image

from .images import findImages

MODEL_NAME = "hf-hub:laion/CLIP-ViT-B-32-DataComp.XL-s13B-b90K"

model, preprocess = open_clip.create_model_from_pretrained(MODEL_NAME)
tokenizer = open_clip.get_tokenizer(MODEL_NAME)
# ^ breaks down text into smaller pieces, that's translated to computer-readable IDs

# Problem: findImages takes in ALL images inside a provided folder path
# and compares ALL images with just one label

# Consider: Comparing just one image with just one label
# Separate function to gather ALL images, and one to gather ONE

def embedImages(path: str, label: str):
    """Fetches images of a folder path, embeds it, and prints it's embedding value"""
    images = findImages(path) # [{ name, instance, path }, ...]
    if not images: return []

    tensor_list = []

    for image in images:
        with Image.open(image) as img:
            tensor_list.append(preprocess(img)) # Convert PLI to 3D tensor: a model that understands

    image_tensors = torch.stack(tensor_list) # torch.cat(tensor_list, dim=0) if there's .unsqueeze(0)
    # ^ expects ONE single combined 4D tensor, not multiple in a list (formatting)
    text = tokenizer([f"a photo of a {label}"]) # Keep it inside a list, else it would error

    with torch.no_grad(): # Use no_grad everytime a model is ran for answers
        image_features = model.encode_image(image_tensors, normalize=True) # The model is being ran, encoded function
        text_features = model.encode_text(text, normalize=True)
        similarity = image_features @ text_features.T # .T flips the shape so it could calculate cleanly
        # [N, 512] @ [1, 512] >>> [N, 512] @ [512, 1] (use .shape to confirm if they're being multiplied cleanly)
        scores = similarity.squeeze(-1).tolist()

    
    return sorted(zip(images, scores), key=lambda x: x[1], reverse=True)
                # Sort only by the first index, which is the score

# .unsqueeze(0) adds a dimension
# .squeeze(-1) removes a dimension [N, 1] = [1], only when comparing one label/item
# 0.18 or less, BAD SIMILARITY
# 0.25 or more, GOOD