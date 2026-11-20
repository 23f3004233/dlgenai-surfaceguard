"""
Model 3: State of the Art SegFormer MiT B5 with 256x800 Resolution and Focal Tversky Loss.
Modular package for 3 channel domain engineering, transformer backbone training, and 4 pass TTA inference.
"""
from .model import build_segformer_model, PositiveMaskedFocalTverskyLoss
from .dataset import UpscaledDefectDataset, build_engineered_3channel, rle_encode, rle_decode, get_train_transforms, get_valid_transforms
