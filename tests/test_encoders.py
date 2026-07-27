import pytest
import torch
from PIL.Image import Image

from dfr.encoders.clip_encoder import ClipEncoder
from tests.mock_encoder import DeterministicMockEncoder
from tests.synthetic_imagery import checkerboard_image, solid_colour_image

UNIT_NORM_TOLERANCE = 1e-5


def test_mock_encoder_returns_unit_norm_image_embeddings(
    mock_encoder: DeterministicMockEncoder, synthetic_images: list[Image]
) -> None:
    embeddings = mock_encoder.encode_images(synthetic_images)
    magnitudes = embeddings.norm(dim=-1)
    assert torch.allclose(magnitudes, torch.ones_like(magnitudes), atol=UNIT_NORM_TOLERANCE)


def test_mock_encoder_returns_unit_norm_text_embeddings(
    mock_encoder: DeterministicMockEncoder,
) -> None:
    embeddings = mock_encoder.encode_texts(["a person in a dark jacket", "an empty corridor"])
    magnitudes = embeddings.norm(dim=-1)
    assert torch.allclose(magnitudes, torch.ones_like(magnitudes), atol=UNIT_NORM_TOLERANCE)


def test_mock_encoder_image_embedding_shape_matches_declared_embedding_dim(
    mock_encoder: DeterministicMockEncoder, synthetic_images: list[Image]
) -> None:
    embeddings = mock_encoder.encode_images(synthetic_images)
    assert embeddings.shape == (len(synthetic_images), mock_encoder.embedding_dim)


def test_mock_encoder_emits_one_feature_norm_per_image(
    mock_encoder: DeterministicMockEncoder, synthetic_images: list[Image]
) -> None:
    encoding = mock_encoder.encode_images_with_feature_norms(synthetic_images)
    assert encoding.pre_projection_feature_norms.shape == (len(synthetic_images),)
    assert bool((encoding.pre_projection_feature_norms > 0).all())


def test_encode_images_returns_the_joint_space_component_of_the_full_encoding(
    mock_encoder: DeterministicMockEncoder, synthetic_images: list[Image]
) -> None:
    encoding = mock_encoder.encode_images_with_feature_norms(synthetic_images)
    assert torch.equal(
        mock_encoder.encode_images(synthetic_images), encoding.joint_space_embeddings
    )


def test_mock_encoder_is_deterministic_across_separately_constructed_instances(
    synthetic_images: list[Image],
) -> None:
    first = DeterministicMockEncoder().encode_images(synthetic_images)
    second = DeterministicMockEncoder().encode_images(synthetic_images)
    assert torch.equal(first, second)


def test_preprocess_rejects_an_empty_image_sequence(
    mock_encoder: DeterministicMockEncoder,
) -> None:
    with pytest.raises(ValueError, match="at least one image"):
        mock_encoder.preprocess([])


def test_encode_texts_rejects_an_empty_caption_sequence(
    mock_encoder: DeterministicMockEncoder,
) -> None:
    with pytest.raises(ValueError, match="at least one caption"):
        mock_encoder.encode_texts([])


@pytest.mark.requires_model_weights
def test_clip_encoder_scores_matching_caption_above_mismatched_caption() -> None:
    encoder = ClipEncoder()
    images = [solid_colour_image((200, 20, 20)), checkerboard_image()]
    captions = ["a plain solid red background", "a black and white checkerboard pattern"]
    similarity = encoder.encode_images(images) @ encoder.encode_texts(captions).T
    assert float(similarity[0, 0]) > float(similarity[0, 1])
    assert float(similarity[1, 1]) > float(similarity[1, 0])


@pytest.mark.requires_model_weights
def test_clip_encoder_joint_space_embeddings_reproduce_the_native_forward_pass() -> None:
    encoder = ClipEncoder()
    images = [solid_colour_image((200, 20, 20)), checkerboard_image()]
    reconstructed = encoder.encode_images(images)
    with torch.inference_mode():
        native = encoder._bundle.model.encode_image(encoder.preprocess(images))
    native_normalized = native / native.norm(dim=-1, keepdim=True)
    assert torch.allclose(reconstructed, native_normalized, atol=1e-4)
