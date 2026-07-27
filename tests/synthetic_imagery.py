import numpy as np
from PIL.Image import Image, fromarray

DEFAULT_SYNTHETIC_SIZE = 224


def solid_colour_image(colour: tuple[int, int, int], size: int = DEFAULT_SYNTHETIC_SIZE) -> Image:
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    canvas[:, :] = colour
    return fromarray(canvas)


def checkerboard_image(size: int = DEFAULT_SYNTHETIC_SIZE, cell_pixels: int = 16) -> Image:
    indices = np.arange(size)
    parity = ((indices[:, None] // cell_pixels) + (indices[None, :] // cell_pixels)) % 2
    luminance = (parity * 255).astype(np.uint8)
    return fromarray(np.stack([luminance] * 3, axis=-1))


def horizontal_gradient_image(size: int = DEFAULT_SYNTHETIC_SIZE) -> Image:
    ramp = np.linspace(0, 255, size).astype(np.uint8)
    luminance = np.tile(ramp, (size, 1))
    return fromarray(np.stack([luminance] * 3, axis=-1))


def white_noise_image(size: int = DEFAULT_SYNTHETIC_SIZE, seed: int = 0) -> Image:
    generator = np.random.default_rng(seed)
    canvas = generator.integers(0, 256, size=(size, size, 3), dtype=np.uint8)
    return fromarray(canvas)
