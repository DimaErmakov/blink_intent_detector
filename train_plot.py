from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

csv_path = Path(
    "/work/nvme/bfdu/dermakov/intentional_vs_unintentional_blinking_detector/"
    "InceptionTime/results/blink_tsv/inception/history.csv"
)
csv_path = Path(
    "/work/nvme/bfdu/dermakov/intentional_vs_unintentional_blinking_detector/"
    "InceptionTime/results/blink_tsv/onedconv/history.csv"
)

df = pd.read_csv(csv_path)
epochs = range(1, len(df) + 1)

# Build filename from path parts after "results" (e.g., "blink_tsv_inception")
parts = csv_path.parent.parts
path_slug = "_".join(parts[parts.index("results") + 1 :]) if "results" in parts else csv_path.parent.name
model_label = csv_path.parent.name

fig, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
fig.suptitle(f"{model_label} Training History ({path_slug})", fontsize=13, fontweight="bold")

# Accuracy
axes[0].plot(epochs, df["accuracy"], marker="o", linewidth=2, color="tab:blue")
axes[0].set_ylabel("Accuracy")
axes[0].set_ylim(0, 1.05)

# Loss
axes[1].plot(epochs, df["loss"], marker="o", linewidth=2, color="tab:red")
axes[1].set_ylabel("Loss")

# Learning Rate
axes[2].plot(epochs, df["learning_rate"], marker="o", linewidth=2, color="tab:green")
axes[2].set_ylabel("Learning Rate")
axes[2].set_xlabel("Epoch")
axes[2].set_xticks(list(epochs))
axes[2].ticklabel_format(axis="y", scilimits=(0, 0))

plt.tight_layout()
output_path = csv_path.parent / f"{path_slug}_training_history.png"
plt.savefig(output_path, dpi=300)
plt.show()

# inception
# precision,accuracy,recall,duration
# 0.915566037735849,0.9452054794520548,0.944949494949495,782.5869631767273


# 1D conv
# precision,accuracy,recall,duration
# 0.9285714285714286,0.958904109589041,0.9727272727272727,641.4833898544312
