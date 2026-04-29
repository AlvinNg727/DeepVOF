import os
import time
from argparse import ArgumentParser

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.amp import GradScaler
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import KITTIDataset
from src.models import DeepVO, PoseLoss
from src.utils import Logger


def load_dataset(cfg: dict) -> tuple[DataLoader, DataLoader]:
    flow_dir = cfg["data"]["flow_dir"]

    def parse_seq_param(seq_list) -> list[str]:
        out = []
        for seq in seq_list:
            out.append(f"{int(seq):02d}")
        return out

    train_seq = parse_seq_param(cfg["data"]["train_seq"])
    val_seq = parse_seq_param(cfg["data"]["val_seq"])

    seq_len = cfg["data"]["seq_len"]
    img_h = cfg["data"]["img_h"]
    img_w = cfg["data"]["img_w"]
    batch_size = cfg["train"]["batch_size"]

    train_dataset = KITTIDataset(
        root_dir="./data/dataset/kitti/dataset",
        sequences=train_seq,
        seq_len=seq_len,
        flow_dir=flow_dir,
        img_size=(img_h, img_w),
        augment=False,
    )
    val_dataset = KITTIDataset(
        root_dir="./data/dataset/kitti/dataset",
        sequences=val_seq,
        seq_len=seq_len,
        flow_dir=flow_dir,
        img_size=(img_h, img_w),
        augment=False,
    )

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    return train_dataloader, val_dataloader


# @torch.compile(mode="reduce-overhead")
def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    device: torch.device,
    grad_clip: float,
    amp_enabled: bool,
    epoch: int,
    epochs: int,
) -> float:
    model.train()
    total_loss = 0.0

    progress_bar = tqdm(
        loader,
        desc=f"Epoch [{epoch:>4}/{epochs}] train",
        leave=False,
        dynamic_ncols=True,
        unit="batch",
    )

    for frames, poses_gt in progress_bar:
        frames, poses_gt = frames.to(device), poses_gt.to(device)
        hidden = model.init_hidden(frames.size(0), device)
        optimizer.zero_grad()

        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            poses_pred, _ = model(frames, hidden)
            loss = criterion(poses_pred, poses_gt)

        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)

        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        progress_bar.set_postfix(
            loss=f"{loss.item():.4f}", scale=f"{scaler.get_scale():.0f}"
        )

    return total_loss / len(loader)


def compute_ate_proxy(pred_poses: np.ndarray, gt_poses: np.ndarray) -> float:
    def acc(poses):
        traj = np.zeros((len(poses) + 1, 3))
        for i, p in enumerate(poses):
            traj[i + 1] = traj[i] + p[:3]
        return traj

    diff = acc(pred_poses) - acc(gt_poses)
    return float(np.sqrt((diff**2).sum(axis=1).mean()))


@torch.no_grad()
# @torch.compile(mode="reduce-overhead")
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    amp_enabled: bool,
    epoch: int,
    epochs: int,
) -> tuple[float, float]:
    model.eval()
    total_loss, all_preds, all_gts = 0.0, [], []

    pbar = tqdm(
        loader,
        desc=f"Epoch [{epoch:>4}/{epochs}]   val ",
        leave=False,
        dynamic_ncols=True,
        unit="batch",
    )

    for frames, poses_gt in pbar:
        frames, poses_gt = frames.to(device), poses_gt.to(device)
        hidden = model.init_hidden(frames.size(0), device)

        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            poses_pred, _ = model(frames, hidden)
            loss = criterion(poses_pred, poses_gt).item()

        total_loss += loss
        all_preds.append(poses_pred.cpu().numpy())
        all_gts.append(poses_gt.cpu().numpy())
        pbar.set_postfix(loss=f"{loss:.4f}")

    preds_np = np.concatenate([p.reshape(-1, 6) for p in all_preds])
    gts_np = np.concatenate([g.reshape(-1, 6) for g in all_gts])
    return total_loss / len(loader), compute_ate_proxy(preds_np, gts_np)


def save_checkpoint(state: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)


def train(
    train_dataloader: DataLoader,
    val_dataloader: DataLoader,
    device: torch.device,
    cfg: dict,
) -> None:
    # Initialize model, loss, optimizer, and scheduler
    model = DeepVO(
        in_channels=4 if cfg["data"]["flow_dir"] else 2,
        dropout=0.5,
    ).to(device)
    criterion = PoseLoss(rotation_weight=cfg["train"]["rotation_weight"])
    optimizer = Adam(model.parameters(), lr=torch.tensor(float(cfg["train"]["lr"])))
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=10)

    amp_enabled = cfg["train"].get("amp", True) and device.type == "cuda"
    scaler = GradScaler(device=device.type, enabled=amp_enabled)

    best_ate = float("inf")
    epochs = cfg["train"]["epochs"]
    grad_clip = cfg["train"]["grad_clip"]
    model_name = cfg["paths"]["model_name"]
    model_dir = os.path.join("models", model_name)

    # check if model already exists (for resuming training)
    if os.path.exists(model_dir):
        raise NotImplementedError(
            f"Model directory {model_dir} already exists. Resuming training is not implemented yet. Please remove or rename the existing directory to start fresh training."
        )

    tqdm.write(f"Training {model_name} for {epochs} epochs...")
    tqdm.write(
        f"Flow input   : {'ON (4 channels)' if cfg['data']['flow_dir'] else 'OFF (2 channels)'}"
    )
    tqdm.write(f"Mixed prec.  : {'ON (float16)' if amp_enabled else 'OFF (float32)'}\n")

    logger = Logger(log_dir=os.path.join(model_dir, "logs"))
    tqdm.write(f"Logging to: {logger.path}")

    # save parameters for reproducibility
    with open(os.path.join(model_dir, "config.yaml"), "w") as f:
        yaml.dump(cfg, f)

    epoch_bar = tqdm(
        range(1, epochs + 1), desc="Training", unit="epoch", dynamic_ncols=True
    )

    for epoch in epoch_bar:
        t0 = time.time()
        lr = optimizer.param_groups[0]["lr"]

        train_loss = train_epoch(
            model,
            train_dataloader,
            criterion,
            optimizer,
            scaler,
            device,
            grad_clip,
            amp_enabled,
            epoch,
            epochs,
        )
        val_loss, val_ate = validate(
            model,
            val_dataloader,
            criterion,
            device,
            amp_enabled,
            epoch,
            epochs,
        )

        scheduler.step(val_loss)
        elapsed = time.time() - t0
        loss_scale = scaler.get_scale() if amp_enabled else 1.0

        logger.log(
            epoch=epoch,
            train_loss=round(train_loss, 6),
            val_loss=round(val_loss, 6),
            val_ate=round(val_ate, 6),
            lr=lr.item(),
            loss_scale=loss_scale,
        )

        epoch_bar.set_postfix(
            train=f"{train_loss:.4f}",
            val=f"{val_loss:.4f}",
            ATE=f"{val_ate:.4f}",
            lr=f"{lr:.2e}",
            scale=f"{loss_scale:.0f}",
            time=f"{elapsed:.1f}s",
        )

        if val_ate < best_ate:
            best_ate = val_ate
            save_checkpoint(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "scaler_state_dict": scaler.state_dict(),
                },
                os.path.join(model_dir, f"{model_name}_best.pth"),
            )
            tqdm.write(
                f"  [Epoch {epoch}] New best ATE: {best_ate:.4f} m  -> checkpoint saved"
            )

        if epoch % 10 == 0:
            save_checkpoint(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "scaler_state_dict": scaler.state_dict(),
                },
                os.path.join(model_dir, f"{model_name}_latest.pth"),
            )
            tqdm.write(f"  [Epoch {epoch}] Periodic checkpoint saved")

    tqdm.write(f"\nTraining complete. Best val ATE: {best_ate:.4f} m")


def main(cfg: dict) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_dataloader, val_dataloader = load_dataset(cfg)

    train(
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        device=device,
        cfg=cfg,
    )


if __name__ == "__main__":
    parser = ArgumentParser(description="Train DeepVO on KITTI Odometry dataset")
    parser.add_argument(
        "--config",
        type=str,
        default="./configs/config_baseline.yaml",
        help="Path to the training configuration file",
    )
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    main(cfg)
