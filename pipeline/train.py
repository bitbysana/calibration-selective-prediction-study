import json
import argparse

import constants
from src.resnet import CifarResNet
from src import checkpoint, data, training


def main(resume):
    constants.ensure_dirs()
    training.set_seed(constants.SEED)
    device = training.get_device()
    model = CifarResNet(constants.DEPTH)
    loader = data.train_loader()
    log, start_epoch, state = [], 0, None

    if resume and constants.CHECKPOINT_PATH.exists():
        saved = checkpoint.read(constants.CHECKPOINT_PATH)
        model.load_state_dict(saved["model"])
        log, start_epoch, state = saved["log"], saved["epoch"], saved["state"]
        print(f"Resuming after epoch {start_epoch}")

    print(f"Training ResNet-{constants.DEPTH} on {device} with {len(loader.dataset)} images")

    def on_epoch_end(record, epoch_state):
        log.append(record)
        checkpoint.save(model, epoch_state, log)
        print(
            f"Epoch {record['epoch']}/{constants.EPOCHS}: "
            f"loss {record['train_loss']:.4f}, "
            f"accuracy {record['train_acc']:.4f}, "
            f"{record['seconds']} s"
        )

    training.train(
        model,
        loader,
        device,
        state=state,
        start_epoch=start_epoch,
        epochs=constants.EPOCHS,
        lr=constants.LEARNING_RATE,
        momentum=constants.MOMENTUM,
        lr_drops=constants.LR_DROPS,
        weight_decay=constants.WEIGHT_DECAY,
        on_epoch_end=on_epoch_end,
    )

    summary = {
        "history": log,
        "device": str(device),
        "depth": constants.DEPTH,
        "epochs": constants.EPOCHS,
        "lr": constants.LEARNING_RATE,
        "batch_size": constants.BATCH_SIZE,
        "train_images": len(loader.dataset),
        "weight_decay": constants.WEIGHT_DECAY,
        "params": sum(parameter.numel() for parameter in model.parameters()),
        "minutes": round(sum(record["seconds"] for record in log) / 60, 1),
    }
    (constants.RESULTS_DIR / "training_log.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved the model to {constants.WEIGHTS_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true", help="continue from the last epoch")
    main(parser.parse_args().resume)
