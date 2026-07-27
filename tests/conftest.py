import pytest
from PIL.Image import Image

from tests.mock_encoder import DeterministicMockEncoder
from tests.synthetic_imagery import (
    checkerboard_image,
    horizontal_gradient_image,
    solid_colour_image,
    white_noise_image,
)


@pytest.fixture
def mock_encoder() -> DeterministicMockEncoder:
    return DeterministicMockEncoder()


@pytest.fixture
def synthetic_images() -> list[Image]:
    return [
        solid_colour_image((220, 30, 30)),
        checkerboard_image(),
        horizontal_gradient_image(),
        white_noise_image(),
    ]
