"""Small helpers: device, seeds, run folders, JSON, and plots."""

import json
import random
from datetime import datetime

import matplotlib
matplotlib.use("Agg")  # save figures to files; no display needed on the VM
import matplotlib.pyplot as plt
import torch


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_run_dir(runs_dir, name):
    timestamp = datetime.now().strftime("%Y_%m_%d_%H%M%S")
    run_dir = runs_dir / f"{timestamp}_{name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=4)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def plot_history(history, title, out_path):
    """Loss curves (left) and val Dice and IoU (right) for one training stage."""
    fig, (ax_loss, ax_metric) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax_loss.plot(history["epochs"], history["train_loss"], label="train loss")
    ax_loss.plot(history["epochs"], history["val_loss"], label="val loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.set_title(f"{title}: loss")
    ax_loss.legend()

    ax_metric.plot(history["epochs"], history["val_dice"], label="val Dice")
    ax_metric.plot(history["epochs"], history["val_iou"], label="val IoU")
    ax_metric.set_xlabel("Epoch")
    ax_metric.set_ylabel("Score")
    ax_metric.set_title(f"{title}: val Dice and IoU")
    ax_metric.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_test_comparison(results, metric, out_path):
    """Grouped bars of one test metric per cell type.

    results: {model_name: {cell_type: {"dice": ..., "iou": ...}}}, e.g. test_results.json.
    """
    model_names = list(results)
    groups = list(next(iter(results.values())))  # "Overall" first, then cell types
    width = 0.8 / len(model_names)

    fig, ax = plt.subplots(figsize=(12, 4.5))
    for i, name in enumerate(model_names):
        xs = [g + i * width for g in range(len(groups))]
        ax.bar(xs, [results[name][group][metric] for group in groups], width, label=name)

    ax.set_xticks([g + width * (len(model_names) - 1) / 2 for g in range(len(groups))])
    ax.set_xticklabels(groups)
    ax.set_ylabel(f"Test {metric}")
    ax.set_ylim(0, 1)
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_summary(histories, results, out_path):
    """Save the main results of a run as text: best epoch per stage, then the test table.

    histories: {"frozen": history, "finetuned": history}, as returned by fit.
    results: same format as test_results.json.
    """
    lines = ["Best epoch (lowest val loss)",
             f"{'Stage':<10} {'Epoch':>7} {'Val Loss':>9} {'Val Dice':>9} {'Val IoU':>9}"]
    for stage, history in histories.items():
        epoch = f"{history['best_epoch']}/{len(history['epochs'])}"
        lines.append(f"{stage:<10} {epoch:>7} {history['best_val_loss']:>9.4f} "
                     f"{history['best_val_dice']:>9.4f} {history['best_val_iou']:>9.4f}")

    lines += ["", "Test results",
              f"{'Cell type':<10} {'Images':>6}   {'Frozen Dice':>11} {'Frozen IoU':>10}   "
              f"{'Finetuned Dice':>14} {'Finetuned IoU':>13}"]
    for name in results["frozen"]:  # "Overall" first, then cell types
        frozen = results["frozen"][name]
        finetuned = results["finetuned"][name]
        lines.append(f"{name:<10} {frozen['n_images']:>6}   {frozen['dice']:>11.4f} {frozen['iou']:>10.4f}   "
                     f"{finetuned['dice']:>14.4f} {finetuned['iou']:>13.4f}")

    out_path.write_text("\n".join(lines) + "\n")
