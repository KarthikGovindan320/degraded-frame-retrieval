from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import open_clip
import torch
from PIL.Image import Image

from dfr.encoders.base import l2_normalize


@dataclass(frozen=True)
class OpenClipBundle:
    model: Any
    preprocess_transform: Any
    tokenizer: Any
    device: torch.device
    model_name: str
    pretrained_tag: str


def load_open_clip_bundle(model_name: str, pretrained_tag: str, device: str) -> OpenClipBundle:
    model, _, preprocess_transform = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained_tag, device=device
    )
    model.eval()
    return OpenClipBundle(
        model=model,
        preprocess_transform=preprocess_transform,
        tokenizer=open_clip.get_tokenizer(model_name),
        device=torch.device(device),
        model_name=model_name,
        pretrained_tag=pretrained_tag,
    )


def embedding_dim_for_model(model_name: str) -> int:
    configuration = open_clip.get_model_config(model_name)
    if configuration is None:
        raise ValueError(f"unknown open_clip model: {model_name}")
    dimension: int = configuration["embed_dim"]
    return dimension


def resolve_square_input_resolution(image_size: int | Sequence[int]) -> int:
    if isinstance(image_size, int):
        return image_size
    distinct_sides = set(image_size)
    if len(distinct_sides) != 1:
        raise ValueError(f"non-square encoder input resolution is not supported: {image_size}")
    return next(iter(distinct_sides))


def preprocess_images(bundle: OpenClipBundle, images: Sequence[Image]) -> torch.Tensor:
    if not images:
        raise ValueError("preprocess requires at least one image")
    pixel_values: torch.Tensor = torch.stack(
        [bundle.preprocess_transform(image) for image in images]
    )
    return pixel_values.to(bundle.device)


@torch.inference_mode()
def encode_texts_with_bundle(bundle: OpenClipBundle, texts: Sequence[str]) -> torch.Tensor:
    if not texts:
        raise ValueError("encode_texts requires at least one caption")
    token_ids = bundle.tokenizer(list(texts)).to(bundle.device)
    text_features: torch.Tensor = bundle.model.encode_text(token_ids)
    return l2_normalize(text_features)
