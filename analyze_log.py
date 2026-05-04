import os
from argparse import ArgumentParser

import matplotlib.pyplot as plt
import pandas as pd


def analyze_log(log_file):
    df = pd.read_csv(log_file)

    fig, axes = plt.subplots(1, 4, figsize=(20, 4))

    # Loss curves
    df.dropna(subset=["epoch", "train_loss", "val_loss"]).plot(
        x="epoch", y=["train_loss", "val_loss"], ax=axes[0], title="Loss"
    )

    # Validation ATE
    df.dropna(subset=["epoch", "val_ate"]).plot(
        x="epoch", y="val_ate", ax=axes[1], title="Val ATE (m)", color="orange"
    )

    # Learning rate schedule
    df.dropna(subset=["epoch", "lr"]).plot(
        x="epoch", y="lr", ax=axes[2], title="Learning Rate", color="green", logy=True
    )

    # t_weight and r_weight curves
    df.dropna(subset=["epoch", "t_weight", "r_weight"]).plot(
        x="epoch",
        y=["t_weight", "r_weight"],
        ax=axes[3],
        title="Loss Weights",
        color=["red", "purple"],
    )

    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    parser = ArgumentParser(description="Analyze training logs")
    parser.add_argument(
        "--model-name",
        type=str,
        default="DeepVOF_baseline",
        help="Name of the model to analyze (default: DeepVOF_baseline)",
    )
    args = parser.parse_args()

    log_file = os.path.join("models", args.model_name, "logs", "log.csv")
    analyze_log(log_file)
