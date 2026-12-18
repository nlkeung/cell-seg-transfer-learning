"""Run one experiment: Stage 1 (frozen encoder), Stage 2 (finetuning), then test.

Run from the repository root:
    python -m src.main
    python -m src.main --quick
    python -m src.main --config path/to/other.yaml

The run name, cell types, and training settings are set in the config file.
"""

import argparse
import random

import torch.nn as nn
import torch.optim as optim
import segmentation_models_pytorch as smp
import yaml

from src.data import ROOT, filter_cell_types, get_split, load_manifest, make_loader
from src.eval import evaluate_test
from src.model import build_model, count_trainable, freeze_encoder, unfreeze_encoder
from src.loss import BCEDiceWithLogitsLoss, BCELovaszWithLogitsLoss
from src.train import fit
from src.utils import (get_device, make_run_dir, plot_history, save_json,
                       save_summary)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=ROOT / "configs" / "all_cells_bce.yaml")
    parser.add_argument("--quick", action="store_true",
                        help="smoke test, small subset and 2 epochs per stage")
    return parser.parse_args()


def main():
    
    # Run setup
    args = parse_args()
    with open(args.config) as f:
        config = yaml.safe_load(f)

    if args.quick:
        config["stage1"]["epochs"] = 2
        config["stage2"]["epochs"] = 2
        config["name"] += "_smoke"
        config["batch_size"] = 8

    device = get_device()
    if not device.type == "cuda":
        config["num_workers"] = 0
    num_workers = config["num_workers"]
    batch_size = config["batch_size"]

    run_dir = make_run_dir(ROOT / "runs", config["name"])
    # Record exactly how this run was produced
    save_json({**config, "quick": args.quick, "device": str(device)}, run_dir / "config.json")
    print(f"Device: {device}. Saving to {run_dir}")

    
    # Data
    # Load manifest, filter by cell type
    rows = load_manifest()
    train_rows = filter_cell_types(get_split(rows, "train"), include=config["cell_types"])
    val_rows = filter_cell_types(get_split(rows, "val"), include=config["cell_types"])
    test_rows = get_split(rows, "test")
    if args.quick:
        train_rows = random.sample(train_rows, k=min(60, len(train_rows)))
        val_rows = random.sample(val_rows, k=min(10, len(val_rows)))
        test_rows = random.sample(test_rows, k=30)
    print(f"Train: {len(train_rows)}, Val: {len(val_rows)}, Test: {len(test_rows)}")

    train_loader = make_loader(train_rows, batch_size, num_workers, shuffle=True, augment=config["augment"])
    val_loader = make_loader(val_rows, batch_size, num_workers)

    
    # Model
    model = build_model(config["encoder"], device=device)
    if config["loss"] == "bce":
        loss_fn = nn.BCEWithLogitsLoss(reduction="mean")
    elif config["loss"] == "bce_dice":
        loss_fn = BCEDiceWithLogitsLoss(bce_weight=0.5, dice_weight=0.5)
    elif config["loss"] == "dice":
        loss_fn = smp.losses.DiceLoss(mode="binary", from_logits=True)
    elif config["loss"] == "bce_lovasz":
        loss_fn = BCELovaszWithLogitsLoss(bce_weight=0.5, lovasz_weight=0.5)
    else:
        raise ModuleNotFoundError("Unrecognized loss function")

    
    # Stage 1: Frozen encoder, training decoder
    freeze_encoder(model)
    print("Stage 1 trainable parameters: {:,} / {:,}".format(*count_trainable(model)))
    optimizer = optim.Adam([p for p in model.parameters() if p.requires_grad],
                           lr=config["stage1"]["lr"])
    history_1, ckpt_1 = fit(model, train_loader, val_loader, loss_fn, optimizer, device,
                            config["stage1"]["epochs"], run_dir, stage="frozen")
    plot_history(history_1, "Stage 1 (encoder frozen)", run_dir / "curves_frozen.png")

    
    # Stage 2: Finetuning from best checkpoint
    model = build_model(config["encoder"], ckpt_path=ckpt_1, device=device)
    unfreeze_encoder(model)
    print("\nStage 2 trainable parameters: {:,} / {:,}".format(*count_trainable(model)))
    optimizer = optim.Adam(model.parameters(), lr=config["stage2"]["lr"])
    history_2, ckpt_2 = fit(model, train_loader, val_loader, loss_fn, optimizer, device,
                            config["stage2"]["epochs"], run_dir, stage="finetuned")
    plot_history(history_2, "Stage 2 (finetuned)", run_dir / "curves_finetuned.png")

    
    # Test 
    # Both checkpoints 
    # On all images and on each cell type
    test_results = {}
    for stage, ckpt in [("frozen", ckpt_1), ("finetuned", ckpt_2)]:
        model = build_model(config["encoder"], ckpt_path=ckpt, device=device)
        test_results[stage] = evaluate_test(model, test_rows, loss_fn, device,
                                            batch_size, num_workers)
    save_json(test_results, run_dir / "test_results.json")
    save_summary({"frozen": history_1, "finetuned": history_2}, test_results,
                 run_dir / "summary.txt")


if __name__ == "__main__":
    main()
