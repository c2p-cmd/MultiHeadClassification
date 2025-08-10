# Datasets for MultiHeadMNIST

<https://www.kaggle.com/datasets/sharanthakur/kannadaenglishmnist>

This folder contains the raw and processed data for training a multi-head model that simultaneously predicts:
- The digit class (0–9)
- The script/language the digit belongs to (English or Kannada)

Two datasets are used:
1. [English MNIST](https://www.kaggle.com/datasets/hojjatk/mnist-dataset)
2. [Kannada MNIST](https://www.kaggle.com/competitions/Kannada-MNIST)

## Directory Structure

```
datasets/
├── english-mnist-dataset/    # Raw files from Kaggle (English)
├── kannada-mnist-dataset/    # Raw CSVs from Kaggle (Kannada)
├── english_mnist/            # Converted .npy files
├── kannada_mnist/            # Converted .npy files
└── README.md
```

## Data Conversion

The raw datasets were converted to NumPy arrays using scripts in `utils/data_to_numpy.py`.

Each converted folder contains:
- `train.npy`: Numpy array of shape `(N, 28, 28)` representing grayscale images, with labels and language
- `test.npy`

These files are ready to be loaded directly for model training.

## Attribution

- **English MNIST**: [Source](https://www.kaggle.com/datasets/hojjatk/mnist-dataset), derived from the original MNIST dataset.
- **Kannada MNIST**: [Source](https://www.kaggle.com/competitions/Kannada-MNIST), provided under the terms of the competition.

These datasets are used solely for learning purposes.
