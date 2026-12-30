"""Convert inline Open WebUI images to the Ollama chat image format."""
import base64
import binascii
from io import BytesIO

from PIL import Image, ImageOps, UnidentifiedImageError


MAX_IMAGES = 4
MAX_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 50_000_000
FORMATS = {
    "data:image/jpeg;base64": "JPEG",
    "data:image/jpg;base64": "JPEG",
    "data:image/png;base64": "PNG",
    "data:image/webp;base64": "WEBP",
    "data:image/gif;base64": "GIF",
}


def image_data(url, max_side):
    header, _, encoded = url.partition(",")
    image_format = FORMATS.get(header.lower())
    if not image_format or not encoded:
        raise ValueError("Прикрепите изображение в формате JPEG, PNG, WebP или GIF.")
    if len(encoded) > 4 * ((MAX_BYTES + 2) // 3):
        raise ValueError("Размер одного изображения должен быть не больше 20 МиБ.")
    try:
        raw = base64.b64decode(encoded, validate=True)
        if len(raw) > MAX_BYTES:
            raise ValueError("Размер одного изображения должен быть не больше 20 МиБ.")
        with Image.open(BytesIO(raw), formats=[image_format]) as image:
            if image.width * image.height > MAX_PIXELS:
                raise ValueError("Разрешение изображения превышает 50 мегапикселей.")
            image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            oriented = ImageOps.exif_transpose(image)
            if oriented.has_transparency_data:
                rgba = oriented.convert("RGBA")
                rgb = Image.new("RGB", rgba.size, "white")
                rgb.paste(rgba, mask=rgba.getchannel("A"))
            else:
                rgb = oriented.convert("RGB")
            # Keep screenshot text sharp and omit metadata such as GPS coordinates.
            rgb.info.clear()
            buffer = BytesIO()
            if image_format == "JPEG":
                rgb.save(buffer, "JPEG", quality=92)
            else:
                rgb.save(buffer, "PNG")
            return base64.b64encode(buffer.getvalue()).decode("ascii")
    except (binascii.Error, UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError) as error:
        raise ValueError("Не удалось прочитать изображение. Проверьте формат и целостность файла.") from error


def prepare_images(messages):
    """Keep the newest images on their original user turns, with a bounded context."""
    remaining = MAX_IMAGES
    for message in reversed(messages):
        if "images" in message:
            urls = message.pop("images")
            if remaining:
                message["images"] = urls[-remaining:]
                remaining -= len(message["images"])
    count = MAX_IMAGES - remaining
    max_side = 1536 if count == 1 else 1200 if count == 2 else 960
    for message in messages:
        if "images" in message:
            message["images"] = [image_data(url, max_side) for url in message["images"]]
