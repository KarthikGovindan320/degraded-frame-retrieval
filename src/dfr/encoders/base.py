from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from PIL.Image import Image


@dataclass(frozen=True)
class ImageEncoding:
    joint_space_embeddings: torch.Tensor
    pre_projection_feature_norms: torch.Tensor


def l2_normalize(embeddings: torch.Tensor) -> torch.Tensor:
    smallest_representable = torch.finfo(embeddings.dtype).tiny
    magnitudes = embeddings.norm(dim=-1, keepdim=True).clamp_min(smallest_representable)
    normalized: torch.Tensor = embeddings / magnitudes
    return normalized


class ImageTextEncoder(ABC):
    @property
    @abstractmethod
    def name(self) -> str: ...

    @property
    @abstractmethod
    def embedding_dim(self) -> int: ...

    @property
    @abstractmethod
    def input_resolution(self) -> int: ...

    @abstractmethod
    def preprocess(self, images: Sequence[Image]) -> torch.Tensor: ...

    @abstractmethod
    def encode_images_with_feature_norms(self, images: Sequence[Image]) -> ImageEncoding: ...

    @abstractmethod
    def encode_texts(self, texts: Sequence[str]) -> torch.Tensor: ...

    def encode_images(self, images: Sequence[Image]) -> torch.Tensor:
        return self.encode_images_with_feature_norms(images).joint_space_embeddings
