"""검출 영역을 한 번에 판독할 수 있도록 순서와 번호를 보존한다."""
import base64
import io
import math

from PIL import Image, ImageDraw, ImageFont


def numbered_sheet(crops, cols):
    if not crops or cols < 1:
        raise ValueError('Expected crops and at least one column')
    side = min(340, 1800 // cols)
    if side < 48:
        raise ValueError("Too many crops for one sheet")
    board = Image.new("RGB", (cols * side, math.ceil(len(crops) / cols) * side), (32, 34, 44))
    draw = ImageDraw.Draw(board)
    try:
        font = ImageFont.truetype("arialbd.ttf", max(16, side // 10))
    except OSError:
        font = ImageFont.load_default()
    bar = max(25, side // 7)
    for i, data in enumerate(crops):
        with Image.open(io.BytesIO(base64.b64decode(data.split(",")[-1]))) as source:
            x, y = (i % cols) * side, (i // cols) * side
            scale = min((side - 6) / source.width, (side - bar - 5) / source.height)
            size = tuple(max(1, round(v * scale)) for v in source.size)
            img = source.convert("RGB").resize(size, Image.Resampling.BILINEAR)
            draw.rectangle((x, y, x + side - 2, y + side - 2), fill=(240, 242, 244))
            board.paste(img, (x + (side - img.width) // 2, y + bar + (side - bar - img.height) // 2))
            draw.text((x + 4, y + 1), str(i + 1), font=font, fill=(10, 10, 10))
    buf = io.BytesIO()
    board.save(buf, format="JPEG", quality=93)
    return buf.getvalue()
