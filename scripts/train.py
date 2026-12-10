"""Train the multi-class 3D UNet that provides the probability maps for SMDGC.

One model is trained per cross-validation fold. The checkpoint with the best validation Dice (mean over the
three subfields) is kept; the test cases of the fold are never seen during training.

Examples:
    python scripts/train.py --fold 0                  # one fold, 100 epochs
    python scripts/train.py --fold all                # the five folds, one after the other
    python scripts/train.py --fold 0 --resume         # continue from checkpoints/fold0/last.pth
    python scripts/train.py --fold 0 --limit 4 --epochs 1   # quick smoke test
"""
import argparse
import csv
import logging
import os
import shutil
import sys
from time import time

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

import monai
from monai.data import list_data_collate
from monai.metrics import DiceMetric
from monai.networks import one_hot

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from smdgc import config as C  # noqa: E402
from smdgc.data import case_files, read_folds, split_cases, transforms  # noqa: E402
from smdgc.model import build_unet  # noqa: E402

# Per-subfield validation Dice columns of the history CSV, in the order of the paper tables: label -> column.
VAL_DICE_COLUMNS = {1: "val_CA1-3", 3: "val_CA4-DG", 2: "val_Subiculum"}
HISTORY_FIELDS = ["epoch", "train_loss", *VAL_DICE_COLUMNS.values()]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", default="0", help=f"fold index 0..{C.N_FOLDS - 1}, or 'all'")
    ap.add_argument("--epochs", type=int, default=C.N_EPOCHS, help="total number of epochs to reach")
    ap.add_argument("--batch-size", type=int, default=C.BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=C.LR)
    ap.add_argument("--weight-decay", type=float, default=C.WEIGHT_DECAY)
    ap.add_argument("--num-workers", type=int, default=C.NUM_WORKERS)
    ap.add_argument("--resume", action="store_true", help="resume from checkpoints/fold<k>/last.pth")
    ap.add_argument("--amp", action="store_true", help="fp16 mixed precision")
    ap.add_argument("--no-cache", action="store_true", help="do not keep the preprocessed volumes in RAM")
    ap.add_argument("--limit", type=int, default=0, help="use only the first N training cases (debug)")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def make_dataset(files, cache):
    if cache:
        return monai.data.CacheDataset(data=files, transform=transforms(), cache_rate=1.0, num_workers=4)
    return monai.data.Dataset(data=files, transform=transforms())


def run_epoch(model, loader, loss_function, dice_metric, device, amp, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    total_loss, steps, skipped = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for batch in tqdm(loader, desc="train" if training else "val", leave=False):
            inputs, labels = batch["img"].to(device), batch["seg"].to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                outputs = model(inputs)
                loss = loss_function(outputs.float(), labels)
            if not torch.isfinite(loss):
                skipped += 1  # never let a non-finite batch update the weights
                continue
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.item()
            steps += 1
            preds = outputs.detach().argmax(dim=1, keepdim=True)
            dice_metric(y_pred=one_hot(preds, C.N_CLASSES), y=one_hot(labels, C.N_CLASSES))
    if skipped:
        print(f"WARNING: skipped {skipped} batches with non-finite loss")
    dice = dice_metric.aggregate().item()
    subfield_dice = dice_metric.aggregate(reduction="mean_batch").tolist()   # one value per label 1..N_CLASSES-1
    dice_metric.reset()
    return total_loss / max(steps, 1), dice, subfield_dice


def train_fold(fold, args):
    monai.utils.set_determinism(seed=args.seed)
    os.makedirs(C.fold_checkpoint_dir(fold), exist_ok=True)
    os.makedirs(os.path.dirname(C.train_history_csv(fold)), exist_ok=True)
    best_path, last_path = C.best_model_path(fold), C.last_checkpoint_path(fold)
    log_dir = os.path.join(C.TENSORBOARD_LOGDIR, f"fold{fold}")

    split = split_cases(read_folds(), fold)
    train_files, val_files = case_files(split["train"]), case_files(split["val"])
    if args.limit:
        train_files, val_files = train_files[:args.limit], val_files[:max(1, args.limit // 4)]
    print(f"Fold {fold}: {len(train_files)} training, {len(val_files)} validation and "
          f"{len(split['test'])} held-out test cases")

    cache = not args.no_cache
    pin = torch.cuda.is_available()
    train_loader = DataLoader(make_dataset(train_files, cache), batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, collate_fn=list_data_collate, pin_memory=pin,
                              persistent_workers=args.num_workers > 0)
    val_loader = DataLoader(make_dataset(val_files, cache), batch_size=args.batch_size,
                            num_workers=args.num_workers, collate_fn=list_data_collate, pin_memory=pin,
                            persistent_workers=args.num_workers > 0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = args.amp and device.type == "cuda"
    model = build_unet().to(device)
    loss_function = monai.losses.DiceLoss(softmax=True, to_onehot_y=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    dice_metric = DiceMetric(include_background=False, reduction="mean")   # mean Dice of the three subfields

    start_epoch, best_metric, best_metric_epoch, history = 0, -1.0, -1, []
    if args.resume:
        ckpt = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"]
        best_metric, best_metric_epoch = ckpt["best_metric"], ckpt["best_metric_epoch"]
        history = ckpt.get("history", [])
        print(f"Resumed from epoch {start_epoch} (best Dice {best_metric:.4f} @ epoch {best_metric_epoch})")
    elif os.path.isdir(log_dir):
        shutil.rmtree(log_dir)
    writer = SummaryWriter(log_dir=log_dir, purge_step=start_epoch + 1 if args.resume else None)

    start_time = time()
    for epoch in range(start_epoch, args.epochs):
        t0 = time()
        print("-" * 10 + f"\nfold {fold} epoch {epoch + 1}/{args.epochs}")
        train_loss, train_dice, _ = run_epoch(model, train_loader, loss_function, dice_metric, device, amp,
                                              optimizer, scaler)
        val_loss, val_dice, val_subfield_dice = run_epoch(model, val_loader, loss_function, dice_metric, device, amp)
        epoch_time = time() - t0

        if val_dice > best_metric:
            best_metric, best_metric_epoch = val_dice, epoch + 1
            torch.save(model.state_dict(), best_path)
            print("Saved new best metric model")
        print(f"Epoch {epoch + 1}\ttrain loss {train_loss:.4f}\ttrain Dice {train_dice:.4f}\t"
              f"val loss {val_loss:.4f}\tval Dice {val_dice:.4f}\tbest {best_metric:.4f} @ {best_metric_epoch}"
              f"\t({epoch_time / 60:.1f} min)", flush=True)

        writer.add_scalars("Train_metrics", {"Loss": train_loss, "Dice Score": train_dice}, epoch + 1)
        writer.add_scalars("Validation metrics", {"Loss": val_loss, "Dice": val_dice}, epoch + 1)
        history.append({"epoch": epoch + 1, "train_loss": train_loss,
                        **{col: val_subfield_dice[label - 1] for label, col in VAL_DICE_COLUMNS.items()}})

        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch + 1, "best_metric": best_metric, "best_metric_epoch": best_metric_epoch,
                    "history": history, "args": vars(args)}, last_path + ".tmp")
        os.replace(last_path + ".tmp", last_path)
        with open(C.train_history_csv(fold), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=HISTORY_FIELDS, extrasaction="ignore")  # resumed old-format rows
            w.writeheader()
            w.writerows(history)

    print(f"Fold {fold} completed in {(time() - start_time) / 60:.1f} minutes, "
          f"best validation Dice: {best_metric:.4f} at epoch: {best_metric_epoch}")
    writer.close()


def main():
    args = parse_args()
    logging.basicConfig(stream=sys.stdout, level=logging.INFO)
    folds = range(C.N_FOLDS) if args.fold == "all" else [int(args.fold)]
    for fold in folds:
        train_fold(fold, args)


if __name__ == "__main__":
    main()
