"""Train one bone-age model using the frozen training and validation splits."""

import argparse
import csv
import hashlib
import json
import math
import platform
import tomllib
from dataclasses import asdict, dataclass, replace
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
import torchvision
from torch import nn

from src.data.archive import DATASET_VERSION
from src.data.audit import LABEL_FILE
from src.data.dataset import DEFAULT_AUGMENTATION, MODEL_NAMES, PREPROCESSING_CONFIG, make_loader
from src.data.paths import PROJECT_ROOT, get_data_dir
from src.data.split import SPLIT_PATH
from src.evaluation.metrics import regression_metrics
from src.models.bone_age import RESNET18_WEIGHTS, build_model


TRAINING_CONFIG = PROJECT_ROOT / "configs/training.toml"
EPOCH_COLUMNS = [
    "epoch", "train_loss", "train_mae_months", "train_rmse_months", "train_n",
    "validation_loss", "validation_mae_months", "validation_rmse_months", "validation_n", "seconds",
]


@dataclass(frozen=True)
class TrainingSettings:
    seed: int
    device: str
    epochs: int
    batch_size: int
    num_workers: int
    learning_rate: float
    optimizer: str
    weight_decay: float
    loss: str
    huber_delta_months: float
    early_stopping_patience: int
    augment: bool
    augmentation_kinds: str = DEFAULT_AUGMENTATION
    dropout: float = 0.0

    def __post_init__(self):
        counts = (self.seed, self.epochs, self.batch_size, self.num_workers, self.early_stopping_patience)
        if any(type(value) is not int for value in counts) or type(self.augment) is not bool:
            raise ValueError("Seed and counts must be integers, and augment must be a boolean.")
        if min(self.epochs, self.batch_size) < 1 or min(self.num_workers, self.early_stopping_patience) < 0:
            raise ValueError("Epochs and batch size must be positive, workers and patience nonnegative.")
        if not 0 <= self.dropout < 1:
            raise ValueError("Dropout must be at least 0 and below 1.")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Learning rate must be finite and positive.")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("Weight decay must be finite and nonnegative.")
        if self.loss not in ("huber", "mae", "mse"):
            raise ValueError("Loss must be huber, mae or mse.")
        if self.loss == "huber" and (not math.isfinite(self.huber_delta_months) or self.huber_delta_months <= 0):
            raise ValueError("Huber delta must be finite and positive.")
        if self.optimizer not in ("adamw", "sgd") or self.device not in ("auto", "cpu", "cuda"):
            raise ValueError("Optimizer must be adamw or sgd. Device must be auto, cpu or cuda.")


def get_device(requested):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but PyTorch cannot use a CUDA device.")
    return torch.device(requested)


def read_training_settings(path=TRAINING_CONFIG):
    with path.open("rb") as source:
        return TrainingSettings(**tomllib.load(source)["training"])


def smoke_settings(settings):
    return replace(settings, epochs=1, batch_size=min(settings.batch_size, 4), num_workers=0)


def run_epoch(model, loader, criterion, device, *, optimizer=None, batch_limit=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    targets, predictions = [], []
    with torch.set_grad_enabled(training):
        for images, ages, _ in islice(loader, batch_limit):
            ages = ages.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            estimates = model(images.to(device))
            if estimates.ndim != 1 or estimates.shape != ages.shape:
                raise ValueError("Expected one scalar prediction per age label.")
            loss = criterion(estimates, ages)
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                raise RuntimeError("Encountered non-finite loss.")
            predictions.append(estimates.detach().to(device="cpu", copy=True))
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss_value * ages.numel()
            targets.append(ages.detach().cpu())
    if not targets:
        raise ValueError("The loader produced no samples.")
    targets = torch.cat(targets)
    predictions = torch.cat(predictions)
    return {"loss": total_loss / targets.numel(), **regression_metrics(targets, predictions), "n": targets.numel()}


def load_best_model(checkpoint_path, *, device="cpu"):
    """Restore an evaluation-ready model using the weights saved in the run."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = build_model(checkpoint["model"], pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval(), checkpoint


def train_run(model_name, settings, run_dir, *, smoke=False, data_dir=None, smoke_image_ids=None):
    started = perf_counter()
    if smoke_image_ids is not None and not smoke:
        raise ValueError("Explicit smoke batches require smoke mode.")
    if smoke:
        settings = smoke_settings(settings)
    device = get_device(settings.device)
    torch.manual_seed(settings.seed)
    run_dir.mkdir(parents=True, exist_ok=False)
    batch_limit = 1 if smoke else None

    data_dir = get_data_dir() if data_dir is None else Path(data_dir)
    spec = {
        "model": model_name,
        "weights": RESNET18_WEIGHTS.name if model_name == "resnet18" else None,
        "dataset": DATASET_VERSION,
        "split_sha256": hashlib.sha256(SPLIT_PATH.read_bytes()).hexdigest(),
        "labels_sha256": hashlib.sha256((data_dir / LABEL_FILE).read_bytes()).hexdigest(),
        "preprocessing": tomllib.loads(PREPROCESSING_CONFIG.read_text(encoding="utf-8")),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "smoke": smoke,
        "smoke_image_ids": smoke_image_ids,
        "batch_limit_per_split": batch_limit,
        "training": asdict(settings),
    }
    (run_dir / "config.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    train_loader = make_loader(
        "train", model_name, batch_size=settings.batch_size, num_workers=settings.num_workers,
        seed=settings.seed, data_dir=data_dir, augment=settings.augment,
        augmentation_kinds=settings.augmentation_kinds,
        image_ids=smoke_image_ids["train"] if smoke_image_ids is not None else None,
    )
    validation_loader = make_loader(
        "validation", model_name, batch_size=settings.batch_size, num_workers=settings.num_workers,
        seed=settings.seed, data_dir=data_dir,
        image_ids=smoke_image_ids["validation"] if smoke_image_ids is not None else None,
    )
    model = build_model(model_name, dropout=settings.dropout).to(device)
    optimizers = {"adamw": torch.optim.AdamW, "sgd": torch.optim.SGD}
    optimizer = optimizers[settings.optimizer](
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=settings.learning_rate, weight_decay=settings.weight_decay,
    )
    if settings.loss == "huber":
        criterion = nn.HuberLoss(delta=settings.huber_delta_months)
    else:
        criterion = {"mae": nn.L1Loss, "mse": nn.MSELoss}[settings.loss]()
    best_mae, best_epoch, stopped_early = math.inf, 0, False
    with (run_dir / "epochs.csv").open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, EPOCH_COLUMNS)
        writer.writeheader()
        for epoch in range(1, settings.epochs + 1):
            epoch_started = perf_counter()
            train = run_epoch(model, train_loader, criterion, device, optimizer=optimizer, batch_limit=batch_limit)
            validation = run_epoch(model, validation_loader, criterion, device, batch_limit=batch_limit)
            seconds = perf_counter() - epoch_started
            if validation["mae_months"] < best_mae:
                best_epoch, best_mae = epoch, validation["mae_months"]
                with TemporaryDirectory(dir=run_dir) as temporary_dir:
                    checkpoint_path = Path(temporary_dir) / "best.pt"
                    torch.save({
                        "model": model_name,
                        "epoch": epoch,
                        "validation": validation,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "config": spec,
                    }, checkpoint_path)
                    checkpoint_path.replace(run_dir / "best.pt")
            writer.writerow({
                "epoch": epoch,
                **{f"train_{key}": value for key, value in train.items()},
                **{f"validation_{key}": value for key, value in validation.items()},
                "seconds": seconds,
            })
            destination.flush()
            print(f"Epoch {epoch:02d} | validation MAE {validation['mae_months']:.3f} months | {seconds:.2f} s")
            if settings.early_stopping_patience and epoch - best_epoch >= settings.early_stopping_patience:
                stopped_early = epoch < settings.epochs
                break
    summary = {
        "best_epoch": best_epoch, "best_validation_mae_months": best_mae, "epochs_completed": epoch,
        "stopped_early": stopped_early, "seconds": perf_counter() - started,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_NAMES, required=True)
    parser.add_argument("--config", type=Path, default=TRAINING_CONFIG)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="Run one training and one validation batch.")
    args = parser.parse_args()
    train_run(args.model, read_training_settings(args.config), args.run_dir, smoke=args.smoke)


if __name__ == "__main__":
    main()
