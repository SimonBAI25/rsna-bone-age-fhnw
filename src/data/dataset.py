"""Load fixed RSNA image/label pairs and inspect one CPU batch."""

import argparse
import tomllib
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, get_worker_info
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as F

from src.data.audit import LABEL_FILE, TRAINING_FOLDER, read_labels
from src.data.paths import PROJECT_ROOT, get_data_dir
from src.data.split import SEED, SPLIT_NAMES, load_split_ids


PREPROCESSING_CONFIG = PROJECT_ROOT / "configs/image_preprocessing.toml"
MODEL_NAMES = ("cnn", "resnet18")


@dataclass(frozen=True)
class TrainAugmentation:
    rotation_degrees: float
    brightness_delta: float

    def __post_init__(self):
        if not 0 <= self.rotation_degrees <= 180 or not 0 <= self.brightness_delta <= 1:
            raise ValueError("Augmentation limits must be valid rotation and brightness values.")

    def sample(self, generator=None):
        rotation, brightness = torch.rand(2, device="cpu", generator=generator).mul(2).sub(1).tolist()
        return rotation * self.rotation_degrees, 1 + brightness * self.brightness_delta


@dataclass(frozen=True)
class ImagePreprocessing:
    size: int
    interpolation: InterpolationMode
    padding_value: int
    channels: int
    mean: tuple[float, ...]
    std: tuple[float, ...]
    augmentation: TrainAugmentation | None = None

    def _resize_long_edge(self, image):
        scale = self.size / max(image.size)
        height = max(1, round(image.height * scale))
        width = max(1, round(image.width * scale))
        return F.resize(image, [height, width], interpolation=self.interpolation)

    def resize_grayscale(self, image):
        return self._resize_long_edge(image.convert("L"))

    def transform(self, image, *, angle=0.0, brightness=1.0):
        """Apply explicit parameters with the same geometry as the random training path."""
        image = self.resize_grayscale(image)
        if angle:
            image = F.rotate(
                image, angle, interpolation=InterpolationMode.BILINEAR, expand=True, fill=self.padding_value
            )
            image = self._resize_long_edge(image)
        if brightness != 1:
            image = F.adjust_brightness(image, brightness)
        horizontal = self.size - image.width
        vertical = self.size - image.height
        image = F.pad(
            image,
            [horizontal // 2, vertical // 2, (horizontal + 1) // 2, (vertical + 1) // 2],
            fill=self.padding_value,
        )
        if self.channels == 3:
            image = image.convert("RGB")
        return F.normalize(F.to_tensor(image), self.mean, self.std)

    def __call__(self, image, *, generator=None):
        if self.augmentation is None:
            return self.transform(image)
        angle, brightness = self.augmentation.sample(generator)
        return self.transform(image, angle=angle, brightness=brightness)


def get_preprocessing(model, *, training=False, augment=None):
    if model not in MODEL_NAMES:
        raise ValueError(f"Unknown preprocessing model {model!r}. Use one of {MODEL_NAMES}.")
    with PREPROCESSING_CONFIG.open("rb") as source:
        config = tomllib.load(source)
    geometry, spec = config["geometry"], config[model]
    augmentation_config = config["augmentation"]
    enabled = augmentation_config["enabled"] if augment is None else augment
    augmentation = None
    if training and enabled:
        augmentation = TrainAugmentation(
            rotation_degrees=augmentation_config["rotation_degrees"],
            brightness_delta=augmentation_config["brightness_delta"],
        )
    preprocessing = ImagePreprocessing(
        size=geometry["size"],
        interpolation=InterpolationMode(geometry["interpolation"]),
        padding_value=geometry["padding_value"],
        channels=spec["channels"],
        mean=tuple(spec["mean"]),
        std=tuple(spec["std"]),
        augmentation=augmentation,
    )
    if preprocessing.size < 1 or not 0 <= preprocessing.padding_value <= 255:
        raise ValueError("Image size and padding must be valid pixel values.")
    if not (
        preprocessing.channels in (1, 3)
        and len(preprocessing.mean) == len(preprocessing.std) == preprocessing.channels
        and all(value > 0 for value in preprocessing.std)
    ):
        raise ValueError(f"Invalid channel count or normalization for {model}.")
    return preprocessing


class BoneAgeDataset(Dataset):
    """Return a float image tensor, age in months and the original image ID."""

    def __init__(self, split, model, *, data_dir=None, augment=None, seed=SEED, image_ids=None):
        if split not in SPLIT_NAMES:
            raise ValueError(f"Unknown split {split!r}. Use one of {SPLIT_NAMES}.")
        self.preprocess = get_preprocessing(model, training=split == "train", augment=augment)
        self.seed = seed
        self.augmentation_generator = None
        split_ids = load_split_ids()[split]
        self.ids = split_ids if image_ids is None else list(image_ids)
        if image_ids is not None and (
            not self.ids or len(set(self.ids)) != len(self.ids) or not set(self.ids).issubset(split_ids)
        ):
            raise ValueError(f"Selected image IDs must be unique and belong to split {split}.")
        root = get_data_dir() if data_dir is None else Path(data_dir).expanduser()
        self.image_dir = root / TRAINING_FOLDER / TRAINING_FOLDER
        label_path = root / LABEL_FILE
        _, _, _, labels, duplicates, invalid = read_labels(label_path.read_bytes())
        if duplicates or invalid or any(image_id not in labels for image_id in self.ids):
            raise ValueError(f"{label_path} has invalid, repeated or missing labels for split {split}.")
        self.ages = {image_id: labels[image_id]["boneage"] for image_id in self.ids}

    def __len__(self):
        return len(self.ids)

    def image_path(self, index):
        return self.image_dir / f"{self.ids[index]}.png"

    def __getitem__(self, index):
        image_id = self.ids[index]
        generator = None
        if self.preprocess.augmentation is not None and get_worker_info() is None:
            if self.augmentation_generator is None:
                self.augmentation_generator = torch.Generator().manual_seed(self.seed)
            generator = self.augmentation_generator
        with Image.open(self.image_path(index), formats=["PNG"]) as image:
            tensor = self.preprocess(image, generator=generator)
        age = torch.tensor(self.ages[image_id], dtype=torch.float32)
        return tensor, age, image_id


def make_loader(split, model, *, batch_size=32, num_workers=0, seed=SEED, data_dir=None, augment=None, image_ids=None):
    dataset = BoneAgeDataset(split, model, data_dir=data_dir, augment=augment, seed=seed, image_ids=image_ids)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=split == "train" and image_ids is None,
        num_workers=num_workers,
        generator=generator,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_NAMES, required=True)
    parser.add_argument("--split", choices=("train", "validation"), default="validation")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--augment", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args()

    loader = make_loader(args.split, args.model, batch_size=args.batch_size, augment=args.augment)
    images, ages, image_ids = next(iter(loader))
    augmented = loader.dataset.preprocess.augmentation is not None
    print(f"{args.model} | {args.split} | {len(loader.dataset)} pairs | augmentation: {augmented}")
    print(f"Images {tuple(images.shape)} {images.dtype} | range [{images.min():.3f}, {images.max():.3f}]")
    print(f"Ages {tuple(ages.shape)} {ages.dtype} | months: {ages.tolist()}")
    print(f"IDs {tuple(image_ids.shape)} {image_ids.dtype} | {image_ids.tolist()}")


if __name__ == "__main__":
    main()
