"""
Model 1: Custom Scratch ResUNet with Squeeze and Excitation
Modular package for data loading, model architecture, training, and inference.
"""
from .model import ScratchResUNet, SqueezeExcitation, ResBlock
from .dataset import IndustrialDataset, rle_encode, rle_decode, get_train_transforms, get_valid_transforms
