import os
from backbone import ARCH

# Ubah lokasi ini sekali sebelum menyalin folder ke tiga eksperimen.
EXTERNAL_DRIVE = r"E:\batch 8\SSL CERVIX V2\malhari + anno"
RAW_DATA_DIR = os.path.join(EXTERNAL_DRIVE, "train")
TEST_DATA_DIR = os.path.join(EXTERNAL_DRIVE, "test")
PATCH_DATA_DIR = os.path.join(EXTERNAL_DRIVE, "dataset_patches_simclr")

# Setiap arsitektur memiliki checkpoint dan hasil sendiri.
RUN_DIR = os.path.join(EXTERNAL_DRIVE, "runs_ta2", ARCH)
CHECKPOINT_DIR = os.path.join(RUN_DIR, "checkpoints_simclr")
FINETUNE_DIR = os.path.join(RUN_DIR, "hasil_finetune_simclr")
KNN_DIR = os.path.join(RUN_DIR, "hasil_knn_simclr")

ARCH_LABEL = {"resnet50": "ResNet50", "densenet121": "DenseNet121",
              "efficientnet_b0": "EfficientNetB0"}[ARCH]
STRATEGY_NAMES = {
    "frozen": f"{ARCH_LABEL}_USULAN_SimCLR_CBAM_FT_A_Frozen",
    "partial": f"{ARCH_LABEL}_USULAN_SimCLR_CBAM_FT_B_Partial",
    "full": f"{ARCH_LABEL}_USULAN_SimCLR_CBAM_FT_C_Full",
    "baseline": f"{ARCH_LABEL}_BASELINE_ImageNet_CBAM",
}

PATCH_SIZE = 256
INPUT_SIZE = 224
BATCH_SIZE = 128
FINETUNE_BATCH_SIZE = 32
EPOCHS = 100
LEARNING_RATE = 3e-4
TEMPERATURE = 0.3
WEIGHT = 1e-4
WARMUP = 10
WORKERS = 8
ACC_STEP = 1
SSL_VAL_RATIO = 0.10
FINETUNE_VAL_RATIO = 0.20
SEED = 42
