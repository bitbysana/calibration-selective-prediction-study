import constants
from src import data


def main():
    constants.ensure_dirs()

    for train in (True, False):
        images = data.cifar(train=train, download=True)
        print(f"{'Training' if train else 'Test'} images: {len(images)}")

    split = data.split_indices()
    print(f"Split: {len(split['train'])} for training, {len(split['val'])} for validation")


if __name__ == "__main__":
    main()
