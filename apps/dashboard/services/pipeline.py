import constants


def pipeline_steps():
    return [
        {
            "title": "Download CIFAR-10",
            "command": "python -m pipeline.download_data",
            "done": (constants.RAW_DIR / "cifar-10-batches-py").exists(),
        },
        {
            "title": f"Train ResNet-{constants.DEPTH}",
            "command": "python -m pipeline.train",
            "done": constants.WEIGHTS_PATH.exists(),
        },
        {
            "title": "Repeat the paper's measurement",
            "command": "python -m pipeline.evaluate",
            "done": (constants.RESULTS_DIR / "reproduction.json").exists(),
        },
        {
            "title": "Blur the images and add noise",
            "command": "python -m pipeline.shift_experiment",
            "done": (constants.RESULTS_DIR / "shift_results.json").exists(),
        },
    ]
