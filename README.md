# Exoplanet Finder

A one-dimensional convolutional neural network (CNN) scores stars using their Kepler brightness measurements. On the held-out test set, the saved model flagged 32 of 570 stars and recovered 3 of the 5 labelled planet hosts. Of the 32 flagged stars, 29 belonged to the negative class.

## Evaluation results

The evaluation script chose the threshold that maximized F1 on the validation set. It then applied that threshold (displayed as **0.756423**) to the test set.

| Split | Stars | Hosts found | Stars flagged | False alarms | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Validation | 1,018 | 3 of 7 | 91 | 88 | 3.3% | 42.9% | 0.061 |
| Test | 570 | 3 of 5 | 32 | 29 | 9.4% | 60.0% | 0.162 |

Test F1 is calculated from the counts. The classifier missed two labelled hosts and correctly classified 536 negative stars. Each test host accounts for 20 percentage points of recall. These results describe candidate screening on this dataset. Confirming a planetary transit requires further evidence.

## Data and light curves

Each CSV row represents one star with 3,197 successive flux measurements. The scripts convert the original labels to binary targets: label 2 becomes 1 for a planet host, and label 1 becomes 0 for the negative class. A stratified split of the 5,087 training-file stars assigns 4,069 stars (30 hosts) to training and 1,018 (7 hosts) to validation. The separate test file supplies the final evaluation. [Kepler labelled time series dataset](https://www.kaggle.com/datasets/keplersmachines/kepler-labelled-time-series-data)

For each star, preprocessing subtracts its mean brightness and divides by its standard deviation. A centered three-reading moving average produces a second channel. The CNN receives both channels so that narrow dips remain visible in the original normalized signal. The inspection script plots both traces for one star of each class against measurement number.

![Normalized and smoothed brightness for one labelled host and one negative star](docs/light-curves.png)

## Model and training

Each input has shape (3197, 2). A convolution with 16 filters of width 9 learns local brightness patterns. Max pooling reduces the sequence length, and a second convolution uses 32 filters of width 7. Global average pooling summarizes each filter across time. A dense layer with 16 units feeds a single sigmoid output. The network has 4,465 trainable parameters.

Training uses Adam, binary cross-entropy and batches of 64 stars. Positive examples receive extra weight based on their rarity in the training split. Early stopping monitors validation precision–recall AUC with a patience of five epochs and restores the best weights.

## Run the project

Use Python 3.11 and run commands from the repository root. Install the dependencies:

```powershell
python -m pip install -r requirements.txt
```

Run `python code/data_download.py` once to populate the data folder.

**Evaluate the saved model.** With exoplanet_cnn.keras in the root and both CSV files in data/, run:

```powershell
python code/evaluate_cnn.py
```

**Download and explore the data.** Download the two CSVs before evaluation or training. Close the plot window to continue.

```powershell
python code/data_download.py
python code/inspect_data.py
python code/prepare_data.py
```

**Train a new model.** This writes exoplanet_cnn.keras in the current directory and replaces an existing file with that name. Retraining can produce different weights, thresholds and results.

```powershell
python code/train_cnn.py
python code/evaluate_cnn.py
```

## Repository guide

- [Detailed project walkthrough (Word)](docs/Project_Guide.docx)
- [Script guide](code/README.md)
- [Dataset setup](data/README.md)
- [Evaluation counts and metrics](results/README.md)
- [Python dependencies](requirements.txt)

## Author

Priyansh Sarkar
