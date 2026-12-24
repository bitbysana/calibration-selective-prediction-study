from enum import StrEnum


class Method(StrEnum):
    SOFTMAX = "softmax"
    TEMPERATURE = "temperature"

    @property
    def title(self):
        return METHOD_TITLES[self]


METHOD_TITLES = {
    Method.SOFTMAX: "Uncalibrated",
    Method.TEMPERATURE: "Temperature scaling",
}
