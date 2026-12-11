from pathlib import Path
import shutil
import kagglehub

# Create a folder for the CSV files.
data_folder = Path(__file__).resolve().parents[1] / "data"
data_folder.mkdir(exist_ok=True)

# Download the Kepler dataset and get the folder where KaggleHub stored it.
download_folder = Path(
    kagglehub.dataset_download("keplersmachines/kepler-labelled-time-series-data")
)

# Find the two CSV files and copy them into our project's data folder.
for filename in ["exoTrain.csv", "exoTest.csv"]:
    source = next(download_folder.rglob(filename))
    destination = data_folder / filename
    shutil.copy2(source, destination)
    print("Ready:", destination)
