import io
import torch
import base64
import random
import threading
import numpy as np
from PIL import Image
from functools import lru_cache

import constants
from shared.enums import Decision
from src import calibration, checkpoint, data, shifts, training

from .outputs import read_result

TOP_CLASSES = 3

predict_lock = threading.Lock()


class LabNotReady(Exception):
    pass


def lab_ready():
    return (
        constants.WEIGHTS_PATH.exists()
        and (constants.RAW_DIR / "cifar-10-batches-py").exists()
        and read_result("shift_results.json") is not None
    )


@lru_cache(maxsize=1)
def load_model():
    model, _ = checkpoint.load_model()

    return model


@lru_cache(maxsize=1)
def load_test_images():
    return data.cifar(train=False)


def png_uri(image):
    pixels = (image.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")

    return f"data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode()}"


def describe_level(image, probs, truth, threshold):
    order = np.argsort(-probs)[:TOP_CLASSES]
    confidence = float(probs.max())

    return {
        "image": png_uri(image),
        "confidence": confidence,
        "correct": int(order[0]) == truth,
        "decision": Decision.DEFER if 1 - confidence > threshold else Decision.ANSWER,
        "classes": [
            {"label": constants.CLASSES[index], "probability": float(probs[index])}
            for index in order
        ],
    }


def shift_levels(shift, index=None):
    if not lab_ready():
        raise LabNotReady

    rule = read_result("shift_results.json")

    with predict_lock:
        images = load_test_images()
        index = random.randrange(len(images)) if index is None else index % len(images)
        image, truth = images[index]
        levels = torch.cat(
            [
                shifts.apply(image[None], shift, severity)
                for severity in range(constants.MAX_SEVERITY + 1)
            ]
        )
        logits = training.predict_logits(load_model(), levels, training.get_device())

    probs = calibration.softmax(logits, rule["temperature"])

    return {
        "index": index,
        "truth": constants.CLASSES[truth],
        "levels": [
            describe_level(level, level_probs, truth, rule["threshold"])
            for level, level_probs in zip(levels, probs)
        ],
    }
