from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from PIL import Image
from pytorch_fid.fid_score import calculate_fid_given_paths
from torchvision.models import ResNet50_Weights, resnet50


DATASET_NAME = "horse2zebra"
MODEL_NAME = "horse2zebra_pretrained"
MODEL_URL = "http://efrosgans.eecs.berkeley.edu/cyclegan/pretrained_models/horse2zebra.pth"
DATASET_URL = "http://efrosgans.eecs.berkeley.edu/cyclegan/datasets/horse2zebra.zip"


@dataclass
class Paths:
    root: Path
    upstream: Path
    artifacts: Path
    checkpoints: Path
    datasets: Path
    results: Path
    generated: Path
    eval_source: Path
    eval_target: Path
    analysis: Path
    charts: Path
    report: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a full pretrained CycleGAN horse2zebra demonstration")
    parser.add_argument("--num-test", type=int, default=60, help="Number of test images to translate")
    parser.add_argument(
        "--force-rerun",
        action="store_true",
        help="Re-run inference even if generated outputs already exist",
    )
    return parser.parse_args()


def resolve_paths() -> Paths:
    root = Path(__file__).resolve().parent
    upstream = root / "external" / "pytorch-CycleGAN-and-pix2pix"
    artifacts = root / "artifacts"
    return Paths(
        root=root,
        upstream=upstream,
        artifacts=artifacts,
        checkpoints=upstream / "checkpoints",
        datasets=upstream / "datasets",
        results=artifacts / "results",
        generated=artifacts / "generated_horse2zebra",
        eval_source=artifacts / "eval_sets" / "source_horses",
        eval_target=artifacts / "eval_sets" / "target_zebras",
        analysis=artifacts / "analysis",
        charts=artifacts / "charts",
        report=artifacts / "report.md",
    )


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"$ {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def ensure_upstream_repo(paths: Paths) -> None:
    if (paths.upstream / "test.py").exists():
        return
    paths.upstream.parent.mkdir(parents=True, exist_ok=True)
    run(["git", "clone", "https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix.git", str(paths.upstream)])


def download_file(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        print(f"Using cached file: {destination}")
        return

    print(f"Downloading {url} -> {destination}")
    with urllib.request.urlopen(url) as response, destination.open("wb") as out:
        shutil.copyfileobj(response, out)


def ensure_dataset(paths: Paths) -> Path:
    dataset_dir = paths.datasets / DATASET_NAME
    if dataset_dir.exists() and (dataset_dir / "testA").exists() and (dataset_dir / "testB").exists():
        print(f"Using cached dataset at {dataset_dir}")
        return dataset_dir

    zip_path = paths.datasets / f"{DATASET_NAME}.zip"
    download_file(DATASET_URL, zip_path)
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)

    print(f"Extracting {zip_path}")
    with zipfile.ZipFile(zip_path, "r") as archive:
        archive.extractall(paths.datasets)
    zip_path.unlink(missing_ok=True)
    return dataset_dir


def ensure_pretrained_model(paths: Paths) -> Path:
    model_file = paths.checkpoints / MODEL_NAME / "latest_net_G.pth"
    download_file(MODEL_URL, model_file)
    return model_file


def sorted_images(folder: Path) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts)


def run_inference(paths: Paths, dataset_dir: Path, num_test: int, force_rerun: bool) -> Path:
    images_dir = paths.results / MODEL_NAME / "test_latest" / "images"
    if images_dir.exists() and list(images_dir.glob("*_fake.png")) and not force_rerun:
        print(f"Using cached inference outputs at {images_dir}")
        return images_dir

    test_a_dir = dataset_dir / "testA"
    available = len(sorted_images(test_a_dir))
    actual_num_test = min(num_test, available)

    run(
        [
            sys.executable,
            "test.py",
            "--dataroot",
            str(test_a_dir),
            "--name",
            MODEL_NAME,
            "--model",
            "test",
            "--no_dropout",
            "--num_test",
            str(actual_num_test),
            "--checkpoints_dir",
            str(paths.checkpoints),
            "--results_dir",
            str(paths.results),
        ],
        cwd=paths.upstream,
    )
    return images_dir


def prepare_eval_sets(paths: Paths, dataset_dir: Path, generated_images_dir: Path, num_test: int) -> dict[str, Any]:
    for folder in [paths.generated, paths.eval_source, paths.eval_target]:
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True, exist_ok=True)

    test_a = sorted_images(dataset_dir / "testA")
    test_b = sorted_images(dataset_dir / "testB")
    actual_num = min(num_test, len(test_a), len(test_b))
    source_subset = test_a[:actual_num]
    target_subset = test_b[:actual_num]

    for source in source_subset:
        shutil.copy2(source, paths.eval_source / source.name)
    for target in target_subset:
        shutil.copy2(target, paths.eval_target / target.name)

    fake_images = sorted(generated_images_dir.glob("*_fake.png"))[:actual_num]
    fake_by_stem = {fake.name.replace("_fake", ""): fake for fake in fake_images}

    copied_pairs: list[dict[str, str]] = []
    for source in source_subset:
        fake_name = source.stem + ".png"
        fake_path = fake_by_stem.get(fake_name)
        if fake_path is None:
            continue
        output_name = source.stem + "_generated.png"
        destination = paths.generated / output_name
        shutil.copy2(fake_path, destination)
        copied_pairs.append({"source": str(source), "generated": str(destination)})

    if not copied_pairs:
        raise RuntimeError("No generated images were found. Inference may have failed.")

    return {
        "num_requested": num_test,
        "num_used": len(copied_pairs),
        "pairs": copied_pairs,
    }


def compute_fid(path_a: Path, path_b: Path) -> float:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return float(
        calculate_fid_given_paths(
            [str(path_a), str(path_b)],
            batch_size=8,
            device=device,
            dims=2048,
            num_workers=0,
        )
    )


def find_class_index(categories: list[str], candidates: list[str]) -> int:
    for idx, name in enumerate(categories):
        if name in candidates:
            return idx
    raise ValueError(f"Could not find class among candidates: {candidates}")


def evaluate_classifier_on_folder(
    model: torch.nn.Module,
    preprocess: Any,
    folder: Path,
    zebra_idx: int,
    horse_idx: int,
    device: torch.device,
    set_name: str,
    categories: list[str],
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    model.eval()
    files = sorted_images(folder)
    softmax = torch.nn.Softmax(dim=1)

    zebra_hits = 0
    horse_hits = 0
    zebra_probs: list[float] = []
    horse_probs: list[float] = []
    rows: list[dict[str, Any]] = []

    batch_tensors: list[torch.Tensor] = []
    batch_paths: list[Path] = []
    batch_size = 16

    def flush_batch() -> None:
        nonlocal zebra_hits, horse_hits
        if not batch_tensors:
            return

        tensor = torch.stack(batch_tensors).to(device)
        with torch.no_grad():
            logits = model(tensor)
            probs = softmax(logits).cpu().numpy()
            preds = np.argmax(probs, axis=1)

        for path, pred, prob in zip(batch_paths, preds, probs):
            zebra_prob = float(prob[zebra_idx])
            horse_prob = float(prob[horse_idx])
            zebra_probs.append(zebra_prob)
            horse_probs.append(horse_prob)
            zebra_hits += int(pred == zebra_idx)
            horse_hits += int(pred == horse_idx)
            rows.append(
                {
                    "set": set_name,
                    "image": path.name,
                    "predicted_label": categories[int(pred)],
                    "zebra_probability": zebra_prob,
                    "horse_probability": horse_prob,
                }
            )

        batch_tensors.clear()
        batch_paths.clear()

    for image_path in files:
        with Image.open(image_path) as img:
            tensor = preprocess(img.convert("RGB"))
        batch_tensors.append(tensor)
        batch_paths.append(image_path)

        if len(batch_tensors) >= batch_size:
            flush_batch()

    flush_batch()

    count = max(len(files), 1)
    metrics = {
        "count": float(len(files)),
        "zebra_top1_accuracy": zebra_hits / count,
        "horse_top1_accuracy": horse_hits / count,
        "mean_zebra_probability": float(np.mean(zebra_probs)) if zebra_probs else 0.0,
        "mean_horse_probability": float(np.mean(horse_probs)) if horse_probs else 0.0,
    }
    return metrics, rows


def build_sample_grid(pairs: list[dict[str, str]], output_path: Path, max_samples: int = 8) -> None:
    sample_pairs = pairs[:max_samples]
    rows = len(sample_pairs)
    fig, axes = plt.subplots(rows, 2, figsize=(10, 2.8 * rows))

    if rows == 1:
        axes = np.array([axes])

    for row, pair in enumerate(sample_pairs):
        source = Image.open(pair["source"]).convert("RGB")
        generated = Image.open(pair["generated"]).convert("RGB")

        axes[row, 0].imshow(source)
        axes[row, 0].set_title("Input horse")
        axes[row, 0].axis("off")

        axes[row, 1].imshow(generated)
        axes[row, 1].set_title("CycleGAN output (zebra)")
        axes[row, 1].axis("off")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_fid_chart(fid_baseline: float, fid_generated: float, output_path: Path) -> None:
    sns.set_theme(style="whitegrid")
    labels = ["Source horses vs real zebras", "Generated zebras vs real zebras"]
    values = [fid_baseline, fid_generated]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, values, color=["#c44e52", "#55a868"])
    ax.set_ylabel("FID (lower is better)")
    ax.set_title("Distribution Alignment to Zebra Domain")
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.2f}", ha="center", va="bottom")
    plt.xticks(rotation=10)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_accuracy_chart(classifier_metrics: dict[str, dict[str, float]], output_path: Path) -> None:
    labels = ["Source horses", "Generated", "Real zebras"]
    values = [
        classifier_metrics["source_horses"]["zebra_top1_accuracy"],
        classifier_metrics["generated"]["zebra_top1_accuracy"],
        classifier_metrics["real_zebras"]["zebra_top1_accuracy"],
    ]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, values, color=["#4c72b0", "#dd8452", "#55a868"])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Top-1 zebra accuracy")
    ax.set_title("ImageNet Classifier Domain Accuracy")

    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.2%}", ha="center", va="bottom")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def write_rows_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["set", "image", "predicted_label", "zebra_probability", "horse_probability"]
    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_report(paths: Paths, metrics: dict[str, Any], pair_count: int) -> None:
    fid = metrics["fid"]
    cls = metrics["classifier"]

    report = f"""# CycleGAN Demonstration Report (Pre-trained, No Training)

## Use Case
- **Task:** Horse to zebra style translation (`horse2zebra`)
- **Model:** Official pre-trained CycleGAN checkpoint (`horse2zebra_pretrained`)
- **Why this case:** It is a canonical CycleGAN benchmark with available public pre-trained weights and ready-to-use evaluation split.

## Run Summary
- Translated images: {pair_count}
- Device used: {metrics['run']['device']}

## Quantitative Metrics
- **FID (source horses vs real zebras):** {fid['source_vs_target']:.4f}
- **FID (generated zebras vs real zebras):** {fid['generated_vs_target']:.4f}
- **FID improvement:** {fid['absolute_improvement']:.4f} ({fid['relative_improvement_percent']:.2f}%)

- **Zebra accuracy (ImageNet top-1):**
  - Source horses: {cls['source_horses']['zebra_top1_accuracy']:.2%}
  - Generated images: {cls['generated']['zebra_top1_accuracy']:.2%}
  - Real zebras: {cls['real_zebras']['zebra_top1_accuracy']:.2%}

## Artifacts
- Sample translations: `artifacts/charts/sample_grid.png`
- FID chart: `artifacts/charts/fid_comparison.png`
- Accuracy chart: `artifacts/charts/zebra_accuracy.png`
- Metrics JSON: `artifacts/analysis/metrics.json`
- Per-image classifier CSV: `artifacts/analysis/per_image_classifier_scores.csv`
- Raw model outputs: `artifacts/results/horse2zebra_pretrained/test_latest/images`
"""

    paths.report.parent.mkdir(parents=True, exist_ok=True)
    paths.report.write_text(report)


def main() -> None:
    args = parse_args()
    paths = resolve_paths()

    ensure_upstream_repo(paths)
    dataset_dir = ensure_dataset(paths)
    ensure_pretrained_model(paths)

    generated_images_dir = run_inference(paths, dataset_dir, args.num_test, args.force_rerun)
    eval_info = prepare_eval_sets(paths, dataset_dir, generated_images_dir, args.num_test)

    print("Computing FID metrics...")
    fid_baseline = compute_fid(paths.eval_source, paths.eval_target)
    fid_generated = compute_fid(paths.generated, paths.eval_target)

    print("Running classifier-based domain analysis...")
    weights = ResNet50_Weights.DEFAULT
    categories = list(weights.meta["categories"])
    zebra_idx = find_class_index(categories, ["zebra"])
    horse_idx = find_class_index(categories, ["sorrel"])

    model = resnet50(weights=weights)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    classifier: dict[str, dict[str, float]] = {}
    all_rows: list[dict[str, Any]] = []

    source_metrics, source_rows = evaluate_classifier_on_folder(
        model,
        weights.transforms(),
        paths.eval_source,
        zebra_idx,
        horse_idx,
        device,
        "source_horses",
        categories,
    )
    generated_metrics, generated_rows = evaluate_classifier_on_folder(
        model,
        weights.transforms(),
        paths.generated,
        zebra_idx,
        horse_idx,
        device,
        "generated",
        categories,
    )
    target_metrics, target_rows = evaluate_classifier_on_folder(
        model,
        weights.transforms(),
        paths.eval_target,
        zebra_idx,
        horse_idx,
        device,
        "real_zebras",
        categories,
    )

    classifier["source_horses"] = source_metrics
    classifier["generated"] = generated_metrics
    classifier["real_zebras"] = target_metrics
    all_rows.extend(source_rows)
    all_rows.extend(generated_rows)
    all_rows.extend(target_rows)

    relative_improvement = ((fid_baseline - fid_generated) / fid_baseline * 100.0) if fid_baseline > 0 else 0.0

    metrics: dict[str, Any] = {
        "run": {
            "num_test_requested": args.num_test,
            "num_test_used": eval_info["num_used"],
            "device": str(device),
            "dataset": DATASET_NAME,
            "model": MODEL_NAME,
        },
        "fid": {
            "source_vs_target": fid_baseline,
            "generated_vs_target": fid_generated,
            "absolute_improvement": fid_baseline - fid_generated,
            "relative_improvement_percent": relative_improvement,
        },
        "classifier": classifier,
        "artifact_paths": {
            "sample_grid": "artifacts/charts/sample_grid.png",
            "fid_chart": "artifacts/charts/fid_comparison.png",
            "accuracy_chart": "artifacts/charts/zebra_accuracy.png",
            "metrics_json": "artifacts/analysis/metrics.json",
            "classifier_csv": "artifacts/analysis/per_image_classifier_scores.csv",
            "raw_results": "artifacts/results/horse2zebra_pretrained/test_latest/images",
        },
    }

    build_sample_grid(eval_info["pairs"], paths.charts / "sample_grid.png")
    plot_fid_chart(fid_baseline, fid_generated, paths.charts / "fid_comparison.png")
    plot_accuracy_chart(classifier, paths.charts / "zebra_accuracy.png")

    paths.analysis.mkdir(parents=True, exist_ok=True)
    (paths.analysis / "metrics.json").write_text(json.dumps(metrics, indent=2))
    write_rows_csv(all_rows, paths.analysis / "per_image_classifier_scores.csv")
    write_report(paths, metrics, eval_info["num_used"])

    print("\nDemo complete.")
    print(f"Report: {paths.report}")
    print(f"Metrics JSON: {paths.analysis / 'metrics.json'}")
    print(f"Charts: {paths.charts}")


if __name__ == "__main__":
    main()
