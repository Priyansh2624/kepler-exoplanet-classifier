# Python scripts

Run commands from the repository root.

| Script | Role |
|---|---|
| data_download.py | Downloads both CSVs into data/. |
| inspect_data.py | Displays the first labelled host and first negative star with raw normalized and smoothed traces. |
| prepare_data.py | Loads the training CSV, converts labels, normalizes each star and checks the moving average. |
| train_cnn.py | Splits stars into groups, creates two-channel inputs and fits the CNN. Saves exoplanet_cnn.keras in the working directory. |
| evaluate_cnn.py | Loads the root model, recreates the validation split, chooses the F1 threshold and prints validation and test counts. |

The evaluation script imports preprocessing from the training code. Importing the module does not launch training.
