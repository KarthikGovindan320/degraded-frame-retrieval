from collections.abc import Sequence

import numpy as np
import torch
from PIL.Image import Image

from dfr.encoders.base import ImageEncoding, ImageTextEncoder, l2_normalize

MOCK_EMBEDDING_DIM = 32
MOCK_INPUT_RESOLUTION = 64
MOCK_PROJECTION_SEED = 20240101
BYTE_HISTOGRAM_BINS = 256


class DeterministicMockEncoder(ImageTextEncoder):
    def __init__(
        self,
        embedding_dim: int = MOCK_EMBEDDING_DIM,
        input_resolution: int = MOCK_INPUT_RESOLUTION,
    ) -> None:
        self._embedding_dim = embedding_dim
        self._input_resolution = input_resolution
        pixels_per_image = 3 * input_resolution * input_resolution
        generator = torch.Generator().manual_seed(MOCK_PROJECTION_SEED)
        self._image_projection = torch.randn(pixels_per_image, embedding_dim, generator=generator)
        self._text_projection = torch.randn(BYTE_HISTOGRAM_BINS, embedding_dim, generator=generator)

    @property
    def name(self) -> str:
        return "mock/deterministic"

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    @property
    def input_resolution(self) -> int:
        return self._input_resolution

    def preprocess(self, images: Sequence[Image]) -> torch.Tensor:
        if not images:
            raise ValueError("preprocess requires at least one image")
        side = self._input_resolution
        resized = [image.convert("RGB").resize((side, side)) for image in images]
        stacked = np.stack([np.asarray(item, dtype=np.float32) / 255.0 for item in resized])
        return torch.from_numpy(stacked).permute(0, 3, 1, 2).contiguous()

    def encode_images_with_feature_norms(self, images: Sequence[Image]) -> ImageEncoding:
        pixel_values = self.preprocess(images)
        features = pixel_values.flatten(start_dim=1) @ self._image_projection
        return ImageEncoding(
            joint_space_embeddings=l2_normalize(features),
            pre_projection_feature_norms=features.norm(dim=-1),
        )

    def encode_texts(self, texts: Sequence[str]) -> torch.Tensor:
        if not texts:
            raise ValueError("encode_texts requires at least one caption")
        histograms = torch.zeros(len(texts), BYTE_HISTOGRAM_BINS)
        for row, text in enumerate(texts):
            for byte_value in text.encode("utf-8"):
                histograms[row, byte_value] += 1.0
        return l2_normalize(histograms @ self._text_projection)
