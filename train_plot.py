from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

base_dir = Path(
    "/work/nvme/bfdu/dermakov/intentional_vs_unintentional_blinking_detector/"
    "InceptionTime/results/blink_tsv"
)

csv_paths = [
    base_dir / "inception" / "history.csv",
    base_dir / "onedconv" / "history.csv",
    base_dir / "dilatedonedconv" / "history.csv",
    base_dir / "nopoolonedconv" / "history.csv",
    base_dir / "separableonedconv" / "history.csv",
]

for csv_path in csv_paths:
    df = pd.read_csv(csv_path)
    epochs = np.arange(1, len(df) + 1)

    parts = csv_path.parent.parts
    path_slug = (
        "_".join(parts[parts.index("results") + 1 :])
        if "results" in parts
        else csv_path.parent.name
    )
    model_label = csv_path.parent.name

    fig, axes = plt.subplots(3, 1, figsize=(9, 8.5), sharex=True, constrained_layout=True)
    fig.suptitle(f"{model_label} Training History", fontsize=13, fontweight="bold")

    # 1. Accuracy (zoomed with clear top margin above 1.0)
    acc = df["accuracy"].to_numpy()
    acc_pad = max((acc.max() - acc.min()) * 0.08, 0.01)
    acc_min = max(0.0, acc.min() - acc_pad)
    acc_max = acc.max() + acc_pad

    axes[0].plot(epochs, acc, linewidth=1.2, color="tab:blue")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(acc_min, acc_max)
    axes[0].set_yticks(np.round(np.linspace(np.ceil(acc_min * 50) / 50, 1.0, 6), 2))

    # 2. Loss (log scale zoomed around the data range with padding)
    loss = np.clip(df["loss"].to_numpy(), 1e-7, None)
    log_min = np.floor(np.log10(loss.min()) * 2) / 2  # nearest 0.5 decade below min
    log_max = np.ceil(np.log10(loss.max()) * 2) / 2   # nearest 0.5 decade above max

    axes[1].plot(epochs, loss, linewidth=1.2, color="tab:red")
    axes[1].set_yscale("log")
    axes[1].set_ylim(10**log_min, 10**log_max)
    axes[1].set_ylabel("Loss (log scale)")

    # 3. Learning Rate
    axes[2].plot(epochs, df["learning_rate"], linewidth=2.0, color="tab:green")
    axes[2].set_ylabel("Learning Rate")
    axes[2].set_xlabel("Epoch")
    axes[2].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    axes[2].xaxis.set_major_locator(MaxNLocator(integer=True, nbins=12))

    for ax in axes:
        ax.grid(True, which="major", linestyle="--", linewidth=0.5, alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    output_path = csv_path.parent / f"{path_slug}_training_history.png"
    plt.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"Saved: {output_path}")