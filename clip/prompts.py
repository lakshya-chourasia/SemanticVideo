"""
Zero-shot prompt templates and 27-dataset evaluation suite registry
matching Sections 2.5, 3.1, and 3.2 of Radford et al. (2021).
"""

from typing import Dict, Tuple


STANDARD_PROMPT: Tuple[str, ...] = (
    "a photo of a {}.",
)

# Multi-template ensembling set for general object & ImageNet zero-shot transfer
ENSEMBLE_TEMPLATES: Tuple[str, ...] = (
    "a photo of a {}.",
    "a bad photo of a {}.",
    "a photo of many {}.",
    "a sculpture of a {}.",
    "a photo of the hard to see {}.",
    "a low resolution photo of the {}.",
    "a rendering of a {}.",
    "graffiti of a {}.",
    "a cropped photo of the {}.",
    "a tattoo of a {}.",
    "the embroidered {}.",
    "a photo of a hard to see {}.",
    "a bright photo of a {}.",
    "a photo of a clean {}.",
    "a photo of a dirty {}.",
    "a dark photo of the {}.",
    "a drawing of a {}.",
    "a photo of my {}.",
    "the plastic {}.",
    "a photo of the cool {}.",
    "a close-up photo of a {}.",
    "a black and white photo of the {}.",
    "a painting of the {}.",
    "a painting of a {}.",
    "a pixelated photo of the {}.",
    "a origami {}.",
    "a toy {}.",
    "a blurry photo of a {}.",
    "a photo of the large {}.",
    "a sketch of a {}.",
    "a embroidered {}.",
    "a pixelated photo of a {}.",
    "itap of the {}.",
    "a photo of the small {}.",
    "a photo of the weird {}.",
    "art of the {}.",
    "a drawing of the {}.",
    "a cartoon {}.",
    "art of a {}.",
    "a close-up photo of the {}.",
)

# Task-specific context templates (Section 3.1 & 3.2)
DOMAIN_TEMPLATES: Dict[str, Tuple[str, ...]] = {
    "pets": ("a photo of a {}, a type of pet.",),
    "food": ("a photo of {}, a type of food.",),
    "aircraft": ("a photo of a {}, a type of aircraft.",),
    "flowers": ("a photo of a {}, a type of flower.",),
    "cars": ("a photo of a {}.", "a photo of the {}."),
    "satellite": ("a centered satellite photo of {}.",),
    "textures": ("a photo of a {} texture.",),
    "digits": ("a photo of the number: \"{}\".",),
    "actions": ("a photo of a person {}.",),
    "scenes": ("a photo of a {}.",),
}

# All 27 datasets evaluated in Figure 4 (Zero-Shot CLIP vs ResNet50 Linear Probe)
DATASET_SUITE_27: Tuple[str, ...] = (
    "Food101",
    "CIFAR10",
    "CIFAR100",
    "Birdsnap",
    "SUN397",
    "StanfordCars",
    "FGVCAircraft",
    "PascalVOC2007",
    "DTD",
    "OxfordPets",
    "Caltech101",
    "Flowers102",
    "MNIST",
    "FER2013",
    "STL10",
    "EuroSAT",
    "RESISC45",
    "GTSRB",
    "KITTI Distance",
    "Country211",
    "PatchCamelyon",
    "UCF101",
    "Kinetics700",
    "CLEVRCounts",
    "HatefulMemes",
    "SST2",
    "ImageNet",
)
