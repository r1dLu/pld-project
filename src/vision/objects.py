from dataclasses import asdict, dataclass

from PIL import Image

SMALL_BELOW, LARGE_ABOVE = 0.05, 0.25


@dataclass
class DetectedObject:
    label: str
    confidence: float
    bbox: tuple
    color: str
    size: str
    position: str

    def to_dict(self) -> dict:
        return asdict(self)


_classes: dict[str, type] = {}


def make_class(label: str) -> type:
    if label not in _classes:
        name = label.title().replace(" ", "")
        _classes[label] = type(name, (DetectedObject,), {"__doc__": f"A {label}."})
    return _classes[label]


def get_size(box: tuple, width: int, height: int) -> str:
    left, top, right, bottom = box
    share = (right - left) * (bottom - top) / (width * height)
    if share < SMALL_BELOW:
        return "small"
    if share > LARGE_ABOVE:
        return "large"
    return "medium"


def get_position(box: tuple, width: int) -> str:
    centre = (box[0] + box[2]) / 2
    if centre < width / 3:
        return "left"
    if centre > width * 2 / 3:
        return "right"
    return "center"


def name_color(hue: int, saturation: int, brightness: int) -> str:
    if brightness < 50:
        return "black"
    if saturation < 45:
        return "white" if brightness > 190 else "gray"
    if hue < 10 or hue >= 245:
        return "red"
    if hue < 30:
        return "orange" if brightness > 170 and saturation > 130 else "brown"
    if hue < 48:
        return "yellow"
    if hue < 120:
        return "green"
    if hue < 180:
        return "blue"
    if hue < 212:
        return "purple"
    return "pink"


def get_color(picture: Image.Image, box: tuple) -> str:
    left, top, right, bottom = box
    edge_x, edge_y = (right - left) * 0.2, (bottom - top) * 0.2
    middle = picture.crop(
        (int(left + edge_x), int(top + edge_y), int(right - edge_x) + 1, int(bottom - edge_y) + 1)
    )
    pixels = middle.convert("RGB").resize((40, 40)).convert("HSV").tobytes()
    names = [name_color(*pixels[i : i + 3]) for i in range(0, len(pixels), 3)]
    return max(sorted(set(names)), key=names.count)
