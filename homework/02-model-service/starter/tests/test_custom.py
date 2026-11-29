from io import BytesIO

import pytest
from PIL import Image
from pydantic import ValidationError

from model import CaptionInput, DEFAULT_ASSETS


def test_image_at_pixel_limit_is_accepted():
    output = BytesIO()
    Image.new("RGB", (1024, 1024)).save(output, format="PNG")
    image = output.getvalue()
    assert CaptionInput(image=image).image == image


def test_token_limit_rejected():
    image = (DEFAULT_ASSETS / "images" / "cats.jpg").read_bytes()
    with pytest.raises(ValidationError) as error:
        CaptionInput(image=image, max_new_tokens=50)
    assert error.value.errors()[0]["loc"] == ("max_new_tokens",)
