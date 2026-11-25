"""Render before/after examples at the configured limits on training images."""

from matplotlib.figure import Figure
from PIL import Image

from src.data.dataset import BoneAgeDataset
from src.data.paths import PROJECT_ROOT


def main():
    dataset = BoneAgeDataset("train", "cnn", augment=True)
    preprocess = dataset.preprocess
    limits = preprocess.augmentation
    variants = [
        (0.0, 1.0, "Ohne Augmentation"),
        (-limits.rotation_degrees, 1 - limits.brightness_delta, "Untere Grenzen"),
        (limits.rotation_degrees, 1 + limits.brightness_delta, "Obere Grenzen"),
    ]
    figure = Figure(figsize=(9, 6.7), layout="constrained")
    axes = figure.subplots(2, len(variants))
    for index, row in enumerate(axes):
        with Image.open(dataset.image_path(index), formats=["PNG"]) as image:
            for axis, (angle, brightness, title) in zip(row, variants):
                tensor = preprocess.transform(image, angle=angle, brightness=brightness)
                axis.imshow(tensor[0], cmap="gray", vmin=0, vmax=1)
                axis.set_axis_off()
                if index == 0:
                    axis.set_title(f"{title}\n{angle:+g}° · Helligkeitsfaktor {brightness:g}")
        row[0].text(
            -0.05, 0.5, f"Train-ID {dataset.ids[index]}",
            rotation=90, ha="center", va="center", transform=row[0].transAxes,
        )

    destination = PROJECT_ROOT / "artifacts/augmentation_preview.png"
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=170)
    print(destination)


if __name__ == "__main__":
    main()
