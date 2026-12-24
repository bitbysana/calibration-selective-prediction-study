import json
import torch
import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

import constants

MEAN = torch.tensor(constants.CIFAR_MEAN).view(1, 3, 1, 1)
STD = torch.tensor(constants.CIFAR_STD).view(1, 3, 1, 1)


def normalise(images):
    return (images - MEAN.to(images.device)) / STD.to(images.device)


def cifar(train, transform=None, download=False):
    return datasets.CIFAR10(
        train=train,
        download=download,
        root=constants.RAW_DIR,
        transform=transform or transforms.ToTensor(),
    )


def split_indices():
    path = constants.PROCESSED_DIR / f"split_{constants.VAL_SIZE}.json"

    if path.exists():
        return json.loads(path.read_text())

    order = np.random.default_rng(constants.SEED).permutation(50_000).tolist()
    split = {
        "val": sorted(order[: constants.VAL_SIZE]),
        "train": sorted(order[constants.VAL_SIZE :]),
    }
    path.write_text(json.dumps(split))

    return split


def train_loader():
    augment = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ]
    )
    indices = split_indices()["train"][: constants.MAX_TRAIN_IMAGES]

    return DataLoader(
        Subset(cifar(train=True, transform=augment), indices),
        shuffle=True,
        drop_last=True,
        batch_size=constants.BATCH_SIZE,
        num_workers=constants.NUM_WORKERS,
        generator=torch.Generator().manual_seed(constants.SEED),
    )


def load_images(split):
    if split == "val":
        dataset = Subset(cifar(train=True), split_indices()["val"])
    else:
        dataset = cifar(train=False)
        dataset = Subset(dataset, range(constants.MAX_TEST_IMAGES or len(dataset)))

    images, labels = zip(*DataLoader(dataset, batch_size=500, num_workers=constants.NUM_WORKERS))

    return torch.cat(images), torch.cat(labels).numpy()
