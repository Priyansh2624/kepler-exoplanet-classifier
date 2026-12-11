# Kepler data

From the repository root run `python code/data_download.py` after installing requirements. The script downloads the public dataset and copies exoTrain.csv and exoTest.csv here. The CSVs are excluded from Git. To download manually, extract both CSVs directly into this folder.

Each row contains LABEL and FLUX.1 through FLUX.3197. Label 2 identifies a labelled host and label 1 the negative class. The measurement index orders the flux readings. The CSV provides no individual timestamps.

[Dataset download](https://www.kaggle.com/datasets/keplersmachines/kepler-labelled-time-series-data)
