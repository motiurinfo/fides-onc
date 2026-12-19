!pip install -q lifelines xgboost transformers tifffile imagecodecs openpyxl
!pip install -q scikit-learn==1.8.0

import os, glob, json, random, warnings, re, math, time, io, shutil, threading, collections
import concurrent.futures as cf
warnings.filterwarnings("ignore")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # deterministic CUDA matmul

import numpy as np
import pandas as pd
import requests
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import xgboost as xgb
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

SEED = 42
def set_global_seed(seed=SEED):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
set_global_seed()

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULTS_DIR = "results_v9"
os.makedirs(RESULTS_DIR, exist_ok=True)
T0 = time.time()
def hours_used():
    return (time.time() - T0) / 3600
print(f"Using device: {DEVICE} ({torch.cuda.device_count()} GPU)")

# ------------------------------- settings -------------------------------
RUN_GBMLGG     = True     # second cohort: TCGA glioma (GBM + LGG), slides read from the public GDC server
RUN_BRCA_P256  = True     # BRCA again with up to 256 patches per patient (Phikon-v2)
FM_NAME        = "phikon_v2"
GBM_MAX_PATCHES  = 256
BRCA_MAX_PATCHES = 256
SEEDS = [42, 1, 7, 13, 99]
N_BOOT = 2000
# Kaggle stops a committed run at 12 h. Extraction stops at EXTRACT_STOP_H, saves a checkpoint and
# the analysis of that cohort is skipped; re-run with this notebook's output attached to resume.
EXTRACT_STOP_H   = 9.5
ANALYSIS_NEED_H  = 1.5    # an analysis starts only if this much time is left before 11.5 h
GDC_WORKERS      = 48     # parallel slide readers (network bound: about 1 s per request)
BRCA_WORKERS     = 8      # parallel patch loaders for the BRCA patch folders (disk/CPU bound)
CKPT_EVERY       = 100    # patients between extraction checkpoints

# Same dataset as the v8 notebook (attach it as an input). Internet must be ON for GDC and Hugging Face.
BRCA_CSV_PATH = "/kaggle/input/datasets/jmalagontorres/tcga-brca-survival-analysis/clinical_data(labels).csv"
BRCA_WSI_DIR  = "/kaggle/input/datasets/jmalagontorres/tcga-brca-survival-analysis/WSIs"
WSI_DIR = BRCA_WSI_DIR     # name used by the copied v8 helper _list_patient_dirs
USE_STAIN_NORM = True
USE_TISSUE_FILTER = True
