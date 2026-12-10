import numpy as np
from pyalicevision import image as avimage

from common import open_image_to_pil


def _write_linear_exr(path, value):
    image = avimage.Image_RGBfColor()
    image.fromNumpyArray(np.full((8, 8, 3), value, dtype=np.float32))
    avimage.writeImage(str(path), image, avimage.ImageWriteOptions())


def test_open_image_to_pil_encodes_linear_exr_as_srgb(tmp_path):
    # RoMa is trained on display-referred sRGB images: a linear 18% grey must reach it as ~118, not 0.18 * 255 = 46
    path = tmp_path / "grey.exr"
    _write_linear_exr(path, 0.18)
    pixels = np.asarray(open_image_to_pil(str(path)))
    assert pixels.dtype == np.uint8
    assert abs(float(pixels.mean()) - 117.7) < 2.0


def test_open_image_to_pil_keeps_srgb_png(tmp_path):
    from PIL import Image
    path = tmp_path / "grey.png"
    Image.fromarray(np.full((8, 8, 3), 46, dtype=np.uint8)).save(path)
    assert np.all(np.asarray(open_image_to_pil(str(path))) == 46)
