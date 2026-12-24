import math
import torch
import torchvision.transforms.functional as TF

import constants
from shared.enums import Shift


def gaussian_blur(images, sigma):
    size = 2 * math.ceil(3 * sigma) + 1

    return TF.gaussian_blur(images, kernel_size=[size, size], sigma=[sigma, sigma])


def gaussian_noise(images, std):
    generator = torch.Generator().manual_seed(constants.SEED)
    noise = torch.randn(images.shape, generator=generator) * std

    return (images + noise).clamp(0.0, 1.0)


CORRUPTIONS = {
    Shift.GAUSSIAN_BLUR: gaussian_blur,
    Shift.GAUSSIAN_NOISE: gaussian_noise,
}


def apply(images, shift, severity):
    if severity == 0:
        return images

    return CORRUPTIONS[shift](images, constants.SHIFTS[shift][severity - 1])
