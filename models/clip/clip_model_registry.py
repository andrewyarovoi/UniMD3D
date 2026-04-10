import torch
from UniMD3D.models.clip import clip

_CLIP_MODEL_CACHE = {}

def get_clip_model(model_name="ViT-B/16"):
    if model_name not in _CLIP_MODEL_CACHE:
        model, _ = clip.load(model_name, device="cpu")
        model.eval()
        _CLIP_MODEL_CACHE[model_name] = model
    return _CLIP_MODEL_CACHE[model_name]