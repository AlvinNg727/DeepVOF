import os
import time
from argparse import ArgumentParser

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.amp import GradScaler
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import KITTIDataset
from src.models import DeepVO, DeepVOF, NewDeepVO, PoseLoss, load_pretrained_flownet
from src.utils import (
    Logger,
    compute_ate,
    compute_mean,
    compute_rpe,
    print_ate_report,
    print_rpe_report,
)

WARMUP_RATIO = 0.05  # use first 5% of the sequence for warmup
WARMUP_MIN = 2
WARMUP_MAX = 15  # to prevent too long warmup


def load_dataset(cfg: dict) -> tuple[DataLoader, list[DataLoader]]:
    flow_dir = cfg["data"]["flow_dir"]

    def parse_seq_param(seq_list) -> list[str]:
        out = []
        for seq in seq_list:
            out.append(f"{int(seq):02d}")
        return out

    train_seq = parse_seq_param(cfg["data"]["train_seq"])
    val_seq = parse_seq_param(cfg["data"]["val_seq"])

    color = cfg["data"]["color"]
    flow_only = cfg["data"]["flow_only"]
    seq_len = cfg["data"]["seq_len"]
    img_h = cfg["data"]["img_h"]
    img_w = cfg["data"]["img_w"]
    stride = cfg["data"]["stride"]
    augment = cfg["data"]["augment"]
    batch_size = cfg["train"]["batch_size"]

    # Compute mean image for normalization (optional, can be set to None to skip)
    if cfg["data"]["compute_mean"]:
        mean_filename = f"{'_'.join(train_seq)}_mean.pt"
        mean_path = os.path.join("data", mean_filename)

        # check if mean already exists to avoid recomputation
        if os.path.exists(mean_path):
            tqdm.write(f"Loading cached mean image from {mean_path}...")
            mean = torch.load(mean_path)
        else:
            tqdm.write("Computing mean image from training set...")
            mean = compute_mean(
                root_dir="./data/dataset/kitti/dataset",
                sequences=train_seq,
                img_size=(img_h, img_w),
            )
            torch.save(mean, mean_path)
    else:
        mean = None

    train_dataset = KITTIDataset(
        root_dir="./data/dataset/kitti/dataset",
        sequences=train_seq,
        color=color,
        seq_len=seq_len,
        flow_dir=flow_dir,
        flow_only=flow_only,
        img_size=(img_h, img_w),
        stride=stride,
        mean=mean,
        augment=augment,
    )
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        prefetch_factor=4,
        persistent_workers=True,
    )

    val_dataloaders = []
    for seq_id in val_seq:
        val_dataset = KITTIDataset(
            root_dir="./data/dataset/kitti/dataset",
            sequences=[seq_id],
            color=color,
            seq_len=seq_len,
            flow_dir=flow_dir,
            flow_only=flow_only,
            img_size=(img_h, img_w),
            stride=1,
            mean=mean,
            augment=False,
        )
        val_dataloader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True,
            prefetch_factor=4,
            persistent_workers=True,
        )
        val_dataloaders.append(val_dataloader)

    return train_dataloader, val_dataloaders


# @torch.compile(mode="reduce-overhead")
def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    device: torch.device,
    grad_clip_cnn: float | None,
    grad_clip_lstm: float | None,
    amp_enabled: bool,
    epoch: int,
    epochs: int,
) -> float:
    model.train()
    total_loss = 0.0
    hidden = None

    pbar = tqdm(
        loader,
        desc=f"Epoch [{epoch:>4}/{epochs}] train",
        leave=False,
        dynamic_ncols=True,
        unit="batch",
    )

    for frames, poses_gt in pbar:
        frames, poses_gt = frames.to(device), poses_gt.to(device)

        if hidden is None:
            hidden = model.init_hidden(frames.size(0), device)
        else:
            hidden = tuple(
                h.detach()[:, : frames.size(0), :].contiguous() for h in hidden
            )

        # hidden = model.init_hidden(frames.size(0), device)

        optimizer.zero_grad()

        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            poses_pred, _ = model(frames, hidden)
            loss = criterion(poses_pred, poses_gt)

        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)

        # Compute per-component gradient norms
        def grad_norm(params):
            total = 0.0
            for p in params:
                if p.grad is not None:
                    total += p.grad.detach().norm(2).item() ** 2
            return total**0.5

        if grad_clip_cnn is not None:
            cnn_norm = grad_norm(model.cnn.parameters())
            if cnn_norm > grad_clip_cnn:
                tqdm.write(
                    f"  [Epoch {epoch}] Gradient norm for CNN ({cnn_norm:.4f}) exceeds clip value ({grad_clip_cnn}). Clipping applied."
                )
            nn.utils.clip_grad_norm_(model.cnn.parameters(), max_norm=grad_clip_cnn)
        elif grad_clip_lstm is not None:
            lstm_norm = grad_norm(model.lstm.parameters())
            if lstm_norm > grad_clip_lstm:
                tqdm.write(
                    f"  [Epoch {epoch}] Gradient norm for LSTM ({lstm_norm:.4f}) exceeds clip value ({grad_clip_lstm}). Clipping applied."
                )
            nn.utils.clip_grad_norm_(model.lstm.parameters(), max_norm=grad_clip_lstm)

        # nn.utils.clip_grad_norm_(model.regressor.parameters(), max_norm=5.0)
        # nn.utils.clip_grad_norm_(criterion.parameters(), max_norm=1.0)

        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        pbar.set_postfix(loss=f"{loss.item():.4f}", scale=f"{scaler.get_scale():.0f}")

    return total_loss / len(loader)


@torch.no_grad()
# @torch.compile(mode="reduce-overhead")
def validate(
    model: nn.Module,
    loaders: list[DataLoader],
    criterion: nn.Module,
    device: torch.device,
    amp_enabled: bool,
    epoch: int,
    epochs: int,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_batches = 0
    ate_scores = []

    seq_bar = tqdm(
        loaders,
        desc=f"Epoch [{epoch:>4}/{epochs}]   val ",
        leave=False,
        dynamic_ncols=True,
        unit="seq",
    )

    for seq_loader in seq_bar:
        hidden = None
        all_preds, all_gts = [], []
        seq_loss = 0.0

        warmup_batches = max(
            WARMUP_MIN, min(WARMUP_MAX, int(len(seq_loader) * WARMUP_RATIO))
        )

        batch_bar = tqdm(
            seq_loader,
            desc=f"Validating Seq {seq_loader.dataset.sequences[0]}",
            leave=False,
            dynamic_ncols=True,
            unit="batch",
        )

        for i, (frames, poses_gt) in enumerate(batch_bar):
            frames, poses_gt = frames.to(device), poses_gt.to(device)

            if hidden is None:
                hidden = model.init_hidden(frames.size(0), device)
            else:
                hidden = tuple(
                    h.detach()[:, : frames.size(0), :].contiguous() for h in hidden
                )

            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                if i < warmup_batches:
                    # Skip loss computation for warmup batches
                    poses_pred, hidden = model(frames, hidden)
                    continue

                poses_pred, hidden = model(frames, hidden)
                loss = criterion(poses_pred, poses_gt).item()

            seq_loss += loss
            all_preds.append(poses_pred.cpu().numpy())
            all_gts.append(poses_gt.cpu().numpy())
            batch_bar.set_postfix(loss=f"{loss:.4f}")

        preds_np = np.concatenate(all_preds).reshape(-1, 6)
        gts_np = np.concatenate(all_gts).reshape(-1, 6)
        seq_ate = compute_ate(preds_np, gts_np, with_scale=True)
        ate_scores.append(seq_ate.trans_ate)

        total_loss += seq_loss
        total_batches += len(seq_loader) - warmup_batches

        seq_bar.set_postfix(
            seq=f"{seq_loader.dataset.sequences[0]}",
            loss=f"{seq_loss / len(seq_loader):.4f}",
            ATE=f"{seq_ate.trans_ate:.4f} m",
        )

    return total_loss / total_batches, float(np.mean(ate_scores))


def save_checkpoint(state: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)


def train(
    train_dataloader: DataLoader,
    val_dataloaders: list[DataLoader],
    device: torch.device,
    cfg: dict,
) -> None:
    use_flow = bool(cfg["data"]["flow_dir"])

    # Input is always two consecutive frames.
    if cfg["data"]["flow_only"]:
        in_channels = 4  # 2 flow channels (u, v) x 2 frames
    elif cfg["data"]["color"]:
        in_channels = 8 if use_flow else 6  # RGB (+ optional flow) x 2 frames
    else:
        in_channels = 4 if use_flow else 2  # Grayscale (+ optional flow) x 2 frames

    # Initialize model, loss, optimizer, and scheduler
    if not cfg["data"]["flow_only"]:
        model = NewDeepVO(
            in_channels=in_channels,
            input_res=(cfg["data"]["img_h"], cfg["data"]["img_w"]),
            lstm_dropout=cfg["train"]["lstm_dropout"],
            conv_dropout=cfg["train"]["conv_dropout"],
        )
        # model = DeepVOF(
        #     in_channels=in_channels,
        #     input_res=(cfg["data"]["img_h"], cfg["data"]["img_w"]),
        #     conv_dropout=cfg["train"]["conv_dropout"],
        #     lstm_dropout=cfg["train"]["lstm_dropout"],
        # )
    else:
        model = DeepVOF(
            in_channels=2,
            input_res=(cfg["data"]["img_h"], cfg["data"]["img_w"]),
            conv_dropout=cfg["train"]["conv_dropout"],
            lstm_dropout=cfg["train"]["lstm_dropout"],
        )
    if cfg["data"]["color"] and not use_flow:
        model = load_pretrained_flownet(model, cfg["paths"]["flownet_checkpoint"])
    model.to(device)
    criterion = PoseLoss().to(device)
    optimizer = AdamW(
        model.parameters(),
        lr=torch.tensor(float(cfg["train"]["lr"])),
        weight_decay=torch.tensor(float(cfg["train"]["weight_decay"])),
    )
    epochs = cfg["train"]["epochs"]
    warmup_epochs = cfg["train"].get("warmup_epochs", 0)
    cosine_scheduler = CosineAnnealingLR(
        optimizer, T_max=epochs - warmup_epochs, eta_min=1e-6
    )
    if warmup_epochs > 0:
        warmup_scheduler = LinearLR(
            optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs
        )
        scheduler = SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[warmup_epochs],
        )
    else:
        scheduler = cosine_scheduler

    amp_enabled = cfg["train"].get("amp", True) and device.type == "cuda"
    scaler = GradScaler(device=device.type, enabled=amp_enabled)

    best_ate = float("inf")
    grad_clip_cnn = cfg["train"]["grad_clip_cnn"]
    grad_clip_lstm = cfg["train"]["grad_clip_lstm"]
    model_name = cfg["paths"]["model_name"]
    model_dir = os.path.join("models", model_name)

    # check if model already exists (for resuming training)
    if os.path.exists(model_dir):
        raise NotImplementedError(
            f"Model directory {model_dir} already exists. Resuming training is not implemented yet. Please remove or rename the existing directory to start fresh training."
        )

    tqdm.write(f"Training {model_name} for {epochs} epochs...")
    tqdm.write(f"Flow input   : {'ON' if cfg['data']['flow_dir'] else 'OFF'}")
    tqdm.write(f"Mixed prec.  : {'ON (float16)' if amp_enabled else 'OFF (float32)'}")
    tqdm.write(f"LR / WD      : {cfg['train']['lr']} / {cfg['train']['weight_decay']}")
    tqdm.write(f"Conv Dropout : {cfg['train']['conv_dropout']}")
    tqdm.write(f"LSTM Dropout : {cfg['train']['lstm_dropout']}")

    logger = Logger(log_dir=os.path.join(model_dir, "logs"))
    tqdm.write(f"Logging to: {logger.path}")

    # save parameters for reproducibility
    with open(os.path.join(model_dir, "config.yaml"), "w") as f:
        yaml.dump(cfg, f)

    epoch_bar = tqdm(
        range(1, epochs + 1), desc="Training", unit="epoch", dynamic_ncols=True
    )

    for epoch in epoch_bar:
        # criterion.reset_epoch_warning()
        t0 = time.time()
        lr = optimizer.param_groups[0]["lr"]

        train_loss = train_epoch(
            model,
            train_dataloader,
            criterion,
            optimizer,
            scaler,
            device,
            grad_clip_cnn,
            grad_clip_lstm,
            amp_enabled,
            epoch,
            epochs,
        )
        val_loss, val_ate = validate(
            model,
            val_dataloaders,
            criterion,
            device,
            amp_enabled,
            epoch,
            epochs,
        )

        scheduler.step()
        elapsed = time.time() - t0
        loss_scale = scaler.get_scale() if amp_enabled else 1.0
        # t_weight = float(torch.exp(criterion.t_weight).item())
        # r_weight = float(torch.exp(criterion.r_weight).item())

        logger.log(
            epoch=epoch,
            train_loss=round(train_loss, 6),
            val_loss=round(val_loss, 6),
            val_ate=round(val_ate, 6),
            lr=round(lr.item(), 6),
            loss_scale=loss_scale,
            # t_weight=round(t_weight, 6),
            # r_weight=round(r_weight, 6),
        )

        epoch_bar.set_postfix(
            train=f"{train_loss:.4f}",
            val=f"{val_loss:.4f}",
            ATE=f"{val_ate:.4f}",
            lr=f"{lr:.2e}",
            # t_weight=f"{t_weight:.4f}",
            # r_weight=f"{r_weight:.4f}",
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

    # Final evaluation on validation set with best checkpoint
    best_checkpoint = torch.load(os.path.join(model_dir, f"{model_name}_best.pth"))
    model.load_state_dict(best_checkpoint["model_state_dict"])

    # Collect all val poses one more time for RPE (reuse validate's collection logic)
    model.eval()
    ate_scores, rpe_scores = [], []
    with torch.no_grad():
        for seq_loader in val_dataloaders:
            tqdm.write(
                f"Evaluating on Seq {seq_loader.dataset.sequences[0]} for final RPE report..."
            )

            hidden = None
            seq_preds, seq_gts = [], []

            for frames, poses_gt in seq_loader:
                frames, poses_gt = frames.to(device), poses_gt.to(device)

                if hidden is None:
                    hidden = model.init_hidden(frames.size(0), device)
                else:
                    hidden = tuple(
                        h.detach()[:, : frames.size(0), :].contiguous() for h in hidden
                    )

                with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                    poses_pred, hidden = model(frames, hidden)

                seq_preds.append(poses_pred.cpu().numpy())
                seq_gts.append(poses_gt.cpu().numpy())

            preds_np = np.concatenate(seq_preds).reshape(-1, 6)
            gts_np = np.concatenate(seq_gts).reshape(-1, 6)

            ate_result = compute_ate(preds_np, gts_np, with_scale=True)
            rpe_result = compute_rpe(
                preds_np, gts_np
            )  # defaults to 100–800 m KITTI lengths
            ate_scores.append(ate_result)
            rpe_scores.append(rpe_result)

            print_ate_report(ate_result, prefix=model_name)
            print_rpe_report(rpe_result, prefix=model_name)

        tqdm.write(
            f"Final Average Translation ATE: {np.mean([a.trans_ate for a in ate_scores]):.4f} m"
        )
        tqdm.write(
            f"Final Average Rotation ATE: {np.mean([a.rot_ate for a in ate_scores]):.4f} deg"
        )


def main(cfg: dict) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_dataloader, val_dataloaders = load_dataset(cfg)

    train(
        train_dataloader=train_dataloader,
        val_dataloaders=val_dataloaders,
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
