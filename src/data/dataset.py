"""Load fixed RSNA image/label pairs and inspect one CPU batch."""

import argparse
import tomllib
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as F

from src.data.audit import LABEL_FILE, TRAINING_FOLDER, read_labels
from src.data.paths import PROJECT_ROOT, get_data_dir
from src.data.split import SEED, SPLIT_NAMES, load_split_ids


PREPROCESSING_CONFIG = PROJECT_ROOT / "configs/image_preprocessing.toml"
MODEL_NAMES = ("cnn", "resnet18")


@dataclass(frozen=True)
class ImagePreprocessing:
    size: int
    interpolation: InterpolationMode
    padding_value: int
    channels: int
    mean: tuple[float, ...]
    std: tuple[float, ...]

    def __call__(self, image):
        image = image.convert("L")
        scale = self.size / max(image.size)
        height = max(1, round(image.height * scale))
        width = max(1, round(image.width * scale))
        image = F.resize(image, [height, width], interpolation=self.interpolation)
        horizontal = self.size - width
        vertical = self.size - height
        image = F.pad(
            image,
            [horizontal // 2, vertical // 2, (horizontal + 1) // 2, (vertical + 1) // 2],
            fill=self.padding_value,
        )
        if self.channels == 3:
            image = image.convert("RGB")
        return F.normalize(F.to_tensor(image), self.mean, self.std)


def get_preprocessing(model):
    if model not in MODEL_NAMES:
        raise ValueError(f"Unknown preprocessing model {model!r}. Use one of {MODEL_NAMES}.")
    with PREPROCESSING_CONFIG.open("rb") as source:
        config = tomllib.load(source)
    geometry, spec = config["geometry"], config[model]
    preprocessing = ImagePreprocessing(
        size=geometry["size"],
        interpolation=InterpolationMode(geometry["interpolation"]),
        padding_value=geometry["padding_value"],
        channels=spec["channels"],
        mean=tuple(spec["mean"]),
        std=tuple(spec["std"]),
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

    def __init__(self, split, model, *, data_dir=None):
        if split not in SPLIT_NAMES:
            raise ValueError(f"Unknown split {split!r}. Use one of {SPLIT_NAMES}.")
        self.preprocess = get_preprocessing(model)
        self.ids = load_split_ids()[split]
        root = get_data_dir() if data_dir is None else Path(data_dir).expanduser()
        self.image_dir = root / TRAINING_FOLDER / TRAINING_FOLDER
        label_path = root / LABEL_FILE
        _, _, _, labels, duplicates, invalid = read_labels(label_path.read_bytes())
        if duplicates or invalid or any(image_id not in labels for image_id in self.ids):
            raise ValueError(f"{label_path} has invalid, repeated or missing labels for split {split}.")
        self.ages = {image_id: labels[image_id]["boneage"] for image_id in self.ids}

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        image_id = self.ids[index]
        path = self.image_dir / f"{image_id}.png"
        with Image.open(path, formats=["PNG"]) as image:
            tensor = self.preprocess(image)
        age = torch.tensor(self.ages[image_id], dtype=torch.float32)
        return tensor, age, image_id


def make_loader(split, model, *, batch_size=32, num_workers=0, seed=SEED, data_dir=None):
    dataset = BoneAgeDataset(split, model, data_dir=data_dir)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=split == "train",
        num_workers=num_workers,
        generator=generator,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_NAMES, required=True)
    parser.add_argument("--split", choices=("train", "validation"), default="validation")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    loader = make_loader(args.split, args.model, batch_size=args.batch_size)
    images, ages, image_ids = next(iter(loader))
    print(f"{args.model} | {args.split} | {len(loader.dataset)} pairs")
    print(f"Images {tuple(images.shape)} {images.dtype} | range [{images.min():.3f}, {images.max():.3f}]")
    print(f"Ages {tuple(ages.shape)} {ages.dtype} | months: {ages.tolist()}")
    print(f"IDs {tuple(image_ids.shape)} {image_ids.dtype} | {image_ids.tolist()}")


if __name__ == "__main__":
    main()
