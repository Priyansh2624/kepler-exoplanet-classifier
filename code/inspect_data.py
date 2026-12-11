from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# Load the training CSV into a table.
csv_path = Path(__file__).resolve().parents[1] / "data" / "exoTrain.csv"
train = pd.read_csv(csv_path)

# Pick the first star in each class.
host = train.loc[train["LABEL"] == 2].iloc[0]
negative = train.loc[train["LABEL"] == 1].iloc[0]

# Make two plots, one above the other, with the same horizontal axis.
fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

for ax, star, title in [
    (axes[0], host, "Star labelled as a planet host"),
    (axes[1], negative, "Star with a negative label"),
]:
    flux = star.loc["FLUX.1":"FLUX.3197"]
    normalized = (flux - flux.mean()) / flux.std()
    smoothed = normalized.rolling(3, center=True, min_periods=1).mean()
    measurement = range(1, len(flux) + 1)

    ax.plot(measurement, normalized, color="silver", linewidth=0.8,
            label="Normalized flux")
    ax.plot(measurement, smoothed, color="navy", linewidth=0.8,
            label="3-point average")
    ax.set_title(title)
    ax.set_ylabel("Normalized flux")

axes[0].legend()
axes[1].set_xlabel("Measurement number")
plt.tight_layout()
plt.show()
