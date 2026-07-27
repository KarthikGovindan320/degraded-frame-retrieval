from collections.abc import Iterator, Sequence
from contextlib import contextmanager

import torch
from PIL.Image import Image

from dfr.encoders.base import ImageEncoding, ImageTextEncoder, l2_normalize
from dfr.encoders.open_clip_runtime import (
    OpenClipBundle,
    embedding_dim_for_model,
    encode_texts_with_bundle,
    load_open_clip_bundle,
    preprocess_images,
    resolve_square_input_resolution,
)

DEFAULT_CLIP_MODEL_NAME = "ViT-B-16"
DEFAULT_CLIP_PRETRAINED_TAG = "laion2b_s34b_b88k"
VISUAL_PROJECTION_ATTRIBUTE = "proj"


@contextmanager
def visual_projection_detached(visual_tower: torch.nn.Module) -> Iterator[torch.Tensor]:
    projection: torch.Tensor = getattr(visual_tower, VISUAL_PROJECTION_ATTRIBUTE)
    setattr(visual_tower, VISUAL_PROJECTION_ATTRIBUTE, None)
    try:
        yield projection
    finally:
        setattr(visual_tower, VISUAL_PROJECTION_ATTRIBUTE, projection)


class ClipEncoder(ImageTextEncoder):
    def __init__(
        self,
        model_name: str = DEFAULT_CLIP_MODEL_NAME,
        pretrained_tag: str = DEFAULT_CLIP_PRETRAINED_TAG,
        device: str = "cpu",
    ) -> None:
        self._bundle: OpenClipBundle = load_open_clip_bundle(model_name, pretrained_tag, device)
        self._embedding_dim = embedding_dim_for_model(model_name)

    @property
    def name(self) -> str:
        return f"{self._bundle.model_name}/{self._bundle.pretrained_tag}"

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    @property
    def input_resolution(self) -> int:
        return resolve_square_input_resolution(self._bundle.model.visual.image_size)

    def preprocess(self, images: Sequence[Image]) -> torch.Tensor:
        return preprocess_images(self._bundle, images)

    @torch.inference_mode()
    def encode_images_with_feature_norms(self, images: Sequence[Image]) -> ImageEncoding:
        pixel_values = self.preprocess(images)
        visual_tower = self._bundle.model.visual
        with visual_projection_detached(visual_tower) as projection:
            pre_projection_features: torch.Tensor = visual_tower(pixel_values)
        joint_space = pre_projection_features @ projection
        return ImageEncoding(
            joint_space_embeddings=l2_normalize(joint_space),
            pre_projection_feature_norms=pre_projection_features.norm(dim=-1),
        )

    def encode_texts(self, texts: Sequence[str]) -> torch.Tensor:
        return encode_texts_with_bundle(self._bundle, texts)
