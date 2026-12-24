from enum import StrEnum


class Shift(StrEnum):
    GAUSSIAN_BLUR = "gaussian_blur"
    GAUSSIAN_NOISE = "gaussian_noise"

    @property
    def title(self):
        return SHIFT_TITLES[self]


SHIFT_TITLES = {
    Shift.GAUSSIAN_BLUR: "Blur",
    Shift.GAUSSIAN_NOISE: "Noise",
}
