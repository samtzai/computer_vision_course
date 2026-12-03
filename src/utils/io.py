"""Reading and writing images."""

from pathlib import Path

import numpy as np
import skimage.io
import skimage.util


def load_image(filename: str | Path, as_gray: bool = False) -> np.ndarray:
    """Load an image from disk as a ``numpy.ndarray``.

    :param filename: path to the file.
    :param as_gray: if ``True``, return a 2D grayscale image (float in [0, 1]).
    """
    image = skimage.io.imread(filename, as_gray=as_gray)
    # Some PNG images include an alpha channel (RGBA); keep only RGB.
    if not as_gray and image.ndim == 3 and image.shape[2] == 4:
        image = image[:, :, :3]
    return image


def save_image(filename: str | Path, image: np.ndarray) -> Path:
    """Save an image, creating the destination folder if it does not exist.

    Float images are converted to ``uint8`` and boolean images to 0/255.
    """
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    if image.dtype == bool:
        image = image.astype(np.uint8) * 255
    elif np.issubdtype(image.dtype, np.floating):
        image = skimage.util.img_as_ubyte(np.clip(image, 0.0, 1.0))
    skimage.io.imsave(filename, image, check_contrast=False)
    return filename
