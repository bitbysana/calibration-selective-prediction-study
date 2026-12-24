from pathlib import Path
from decouple import config

from shared.enums import RunProfile, Shift

ROOT = Path(__file__).resolve().parent
PROFILE = RunProfile(config("RUN_PROFILE", default=RunProfile.FULL))


def by_profile(full, quick):
    return {RunProfile.FULL: full, RunProfile.QUICK: quick}[PROFILE]


RAW_DIR = ROOT / "data/raw"
PROCESSED_DIR = ROOT / "data/processed"
MODELS_DIR = ROOT / "models" / PROFILE
RESULTS_DIR = ROOT / "outputs" / PROFILE / "results"
FIGURES_DIR = ROOT / "outputs" / PROFILE / "figures"

SEED = 42
VAL_SIZE = by_profile(full=5000, quick=500)
MAX_TRAIN_IMAGES = by_profile(full=None, quick=1000)
MAX_TEST_IMAGES = by_profile(full=None, quick=500)
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)
CLASSES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)

DEPTH = 20
EPOCHS = by_profile(full=60, quick=1)
BATCH_SIZE = 128
LEARNING_RATE = 0.1
MOMENTUM = 0.9
WEIGHT_DECAY = 1e-4
LR_DROPS = (0.5, 0.75)
NUM_WORKERS = by_profile(full=2, quick=0)

ECE_BINS = 15
DEFER_RATE = 0.10
TEMPERATURE_RANGE = (0.5, 3.0)
TEMPERATURE_STEP = 0.05

SHIFTS = {
    Shift.GAUSSIAN_BLUR: (0.4, 0.6, 0.7, 0.8, 1.0),
    Shift.GAUSSIAN_NOISE: (0.04, 0.06, 0.08, 0.09, 0.10),
}
MAX_SEVERITY = 5

PAPER = {
    "model": "ResNet-110",
    "source": "Guo et al. (2017), Tables 1, S2 and S3",
    "error": 0.0621,
    "ece_softmax": 0.046,
    "ece_temperature": 0.0083,
    "nll_softmax": 0.3285,
    "nll_temperature": 0.2102,
}

WEIGHTS_PATH = MODELS_DIR / f"resnet{DEPTH}.pt"
CHECKPOINT_PATH = MODELS_DIR / "checkpoint.pt"


def ensure_dirs():
    for directory in (RAW_DIR, PROCESSED_DIR, MODELS_DIR, RESULTS_DIR, FIGURES_DIR):
        directory.mkdir(parents=True, exist_ok=True)
