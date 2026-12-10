"""Central configuration: paths and hyperparameters shared by all scripts.

The three output roots can be redirected without editing this file, e.g. for a dry run:
    SMDGC_DATA_DIR, SMDGC_RESULTS_DIR, SMDGC_CHECKPOINT_DIR
"""
import os

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------- data
DATA_DIR = os.environ.get("SMDGC_DATA_DIR", os.path.join(ROOT_DIR, "data"))
RAW_DIR = os.path.join(DATA_DIR, "raw", "mni-hisub25", "mri_dataset")   # s01 ... s25
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")                     # {t1,t2,label}/<case>.nii.gz
SPLIT_DIR = os.path.join(DATA_DIR, "splits")
FOLDS_CSV = os.path.join(SPLIT_DIR, "folds.csv")                        # case,subject,side,fold

# File names of the Kulaga-Yoskovitz (MNI-HISUB25) release, 0.4 mm isotropic MNI152 space.
RAW_IMAGE_PATTERN = {
    "t1": "{subject}_t1w_hires_defaced_MNI.nii.gz",
    "t2": "{subject}_t2w_hires_defaced_MNI.nii.gz",
}
RAW_LABEL_PATTERN = "{subject}_hippolabels_hres_{side}_MNI.nii.gz"
SIDES = ("L", "R")

# Label values as stored in the dataset (checked against its probabilistic maps).
CLASS_NAMES = ("Background", "CA1-3", "SUB", "CA4/DG")
CLASS_KEYS = ("background", "ca13", "sub", "ca4dg")     # column suffixes in the metric tables
N_CLASSES = len(CLASS_NAMES)
REPORT_LABELS = (1, 3, 2)  # order of the subfields in the tables of the paper: CA1-3, CA4/DG, SUB

# Crop around the hippocampus: a fixed box in the 452 x 542 x 452 MNI grid for each side. It contains the
# labels of all 25 subjects with a margin of at least 8 voxels. Every size is a multiple of 16 (UNet strides).
CROP_SIZE = (112, 144, 128)
CROP_CENTER = {"L": (165, 254, 154), "R": (282, 258, 152)}
FLIP_SIDE = "L"            # left crops are mirrored along x, so all 50 samples share one orientation

MODALITIES = ("t2",)       # UNet input channels: any of "t1", "t2"
GC_INTENSITY_MODALITY = "t2"   # image that provides I_x in the smoothness term of the graph cut

N_FOLDS = 5                # 5-fold cross validation over subjects (both sides of a subject stay together)
SPLIT_SEED = 42
VAL_SUBJECTS = 2           # training subjects held out for model selection in each fold

# ---------------------------------------------------------------- outputs
CHECKPOINT_DIR = os.environ.get("SMDGC_CHECKPOINT_DIR", os.path.join(ROOT_DIR, "checkpoints"))
RESULTS_DIR = os.environ.get("SMDGC_RESULTS_DIR", os.path.join(ROOT_DIR, "results"))
TENSORBOARD_LOGDIR = os.path.join(RESULTS_DIR, "logs")
UNET_OUTPUT_DIR = os.path.join(RESULTS_DIR, "unet_outputs")     # <case>_prob.nii.gz, <case>_pred.nii.gz
ASSETS_DIR = os.path.join(ROOT_DIR, "assets")


def fold_checkpoint_dir(fold):
    return os.path.join(CHECKPOINT_DIR, f"fold{fold}")


def best_model_path(fold):
    return os.path.join(fold_checkpoint_dir(fold), "best_model.pth")


def last_checkpoint_path(fold):
    return os.path.join(fold_checkpoint_dir(fold), "last.pth")


def train_history_csv(fold):
    return os.path.join(RESULTS_DIR, f"fold{fold}", f"log_fold{fold}.csv")   # per-epoch training history


def graphcut_output_dir(name):
    return os.path.join(RESULTS_DIR, f"{name}_outputs")             # <case>.nii.gz, timing.csv


# ---------------------------------------------------------------- model / training (Sec. 3.3 of the paper)
UNET_CHANNELS = (16, 32, 64, 128, 256)
UNET_STRIDES = (2, 2, 2, 2)
UNET_NUM_RES_UNITS = 2
BATCH_SIZE = 2
N_EPOCHS = 100
LR = 1e-4
WEIGHT_DECAY = 1e-5
NUM_WORKERS = 4

# ---------------------------------------------------------------- graph cut
KAPPA = 0.5                # threshold on the UNet probabilities that defines the shape template (Sec. 2.3)
TAU = 0.5                  # UNet confidence threshold of the deep-learned alpha-beta swap (Eq. 11)
CONNECTIVITY = 26          # neighbourhood Ne(x): 6, 18 or 26
LAMBDA_MODE = "voxel"      # "voxel": lambda(x) = LAMBDA_SCALE * psi(x); "mean": its volume mean; "none": 1
LAMBDA_SCALE = 1.0         # the constant P of lambda_DGC = P * psi_UN
SHAPE_WEIGHT = 1.0         # multiplies eta * S_DGC; 1 is the energy of the paper
DELTA_EPS = 1e-2           # numerical floor of delta(x, y)_DGC (Eq. 8), which divides the smoothness term
PROB_EPS = 1e-6            # probabilities are clipped to [PROB_EPS, 1] before the logarithm (Eq. 9)
ROI_THRESHOLD = 1e-3       # the graph covers the box around voxels with 1 - Pr(background) above this
ROI_MARGIN = 5             # voxels added on every side of that box
MAX_CYCLES = 10            # upper bound on cycles over all label pairs

# name -> (shape term, swap type). "smdgc" is the proposed method, the others are its ablations.
GRAPHCUT_VARIANTS = {
    "smdgc": {"use_shape": True, "swap": "deep"},
    "dgc-dlswap": {"use_shape": False, "swap": "deep"},
    "dgc-swap": {"use_shape": False, "swap": "standard"},
}
