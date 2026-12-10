"""Goal colors in the public navigation instruction, in checkpoint order."""
import re

import torch

from ...dataset.normalization import IMAGENET_MEAN, IMAGENET_STD

GOAL_COLORS = ("red", "green", "blue", "yellow")


def color_index(instruction: str) -> int:
    words = set(re.findall(r"[a-z]+", instruction.lower()))
    matches = [i for i, color in enumerate(GOAL_COLORS) if color in words]
    if len(matches) != 1:
        raise ValueError(f"Expected one target color in {instruction!r}")
    return matches[0]


def emphasize_target(image: torch.Tensor, target: torch.Tensor, normalization: str) -> torch.Tensor:
    """Desaturate competing marker hues; retain texture, lighting and the requested hue."""
    if normalization == "imagenet":
        scale = image.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
        offset = image.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    elif normalization == "unit":
        scale, offset = 1., 0.
    else:
        raise ValueError(f"Unknown image normalization: {normalization}")
    rgb = image * scale + offset
    red, green, blue = rgb.unbind(1)
    # Hue scores are invariant to a common brightness offset. Yellow has both
    # red and green above blue; gray walls have low scores for every hue.
    scores = torch.stack((red - torch.maximum(green, blue), green - torch.maximum(red, blue),
                          blue - torch.maximum(red, green), torch.minimum(red, green) - blue), dim=1)
    saturation, hue = scores.max(1)
    weight = ((saturation - 0.10) / 0.15).clamp(0, 1) * (hue != target[:, None, None])
    gray = rgb.mean(1, keepdim=True)
    return (torch.lerp(rgb, gray, weight.unsqueeze(1)) - offset) / scale
