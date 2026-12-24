import torch
from collections import Counter

import constants
from src.resnet import CifarResNet


def read(path):
    with torch.serialization.safe_globals([Counter]):
        return torch.load(path, map_location="cpu", weights_only=True)


def save(model, state, log):
    weights = {"model": model.state_dict(), "depth": constants.DEPTH, "epoch": log[-1]["epoch"]}
    torch.save(weights, constants.WEIGHTS_PATH)
    torch.save({"state": state, "log": log, **weights}, constants.CHECKPOINT_PATH)


def load_model():
    weights = read(constants.WEIGHTS_PATH)
    model = CifarResNet(weights["depth"])
    model.load_state_dict(weights["model"])

    return model.eval(), weights
