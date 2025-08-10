# MultiHeadMNIST

Multi-task CNN that learns to classify both the digit (0–9) and the script/language (English vs Kannada) from 28×28 grayscale images. The project combines English MNIST and Kannada-MNIST, performs light augmentation, and trains a simple two-head Keras model. Trained models (for Apple Silicon/MPS and CUDA) and TensorFlow.js exports are included.

## What’s inside

- End-to-end notebooks for training and inference
- Data pipeline that merges English MNIST and Kannada-MNIST into a unified NumPy format
- Simple multi-head CNN (digit head + language head)
- TensorBoard logs for training/validation
- Saved Keras models for MPS/CUDA and TFJS exports

## Project structure

```
MultiHeadMNIST/
├── datasets/                     # Raw and converted datasets (see datasets/README.md)
│   ├── english-mnist-dataset/    # Raw MNIST files
│   ├── kannada-mnist-dataset/    # Raw Kannada-MNIST CSVs
│   ├── english_mnist/            # Converted .npy
│   ├── kannada_mnist/            # Converted .npy
│   └── combined/                 # Unified {train,test}.npy used by notebooks
├── inference/
│   └── inference.ipynb           # Load saved model(s), evaluate, and visualize
├── models/                       # Pretrained artifacts (MPS and CUDA variants)
│   ├── CUDA/
│   └── MPS/
├── training/
│   ├── logs/                     # TensorBoard logs (train/validation)
│   └── train.ipynb               # Data loading, augmentation, model, training, export
└── utils/
		├── data_to_numpy.py          # Scripts to convert raw datasets to NumPy
		└── download_data.ipynb       # Optional dataset download helper
```

## Data format

Converted datasets are stored as NumPy arrays with fields:

- `img`: (28, 28) uint8 grayscale image
- `digit`: int label in [0–9]
- `language`: string label in {"English", "Kannada"}

The training notebook converts grayscale to RGB on-the-fly (by channel stacking) and normalizes to [0, 1]. It also applies light augmentation (small random rotation and Gaussian noise) for robustness.

See [`datasets/README.md`](./datasets/README.md) for dataset sources and conversion notes.

## Model overview

- Framework: TensorFlow/Keras
- Input: 28×28×3 (grayscale stacked to 3 channels)
- Body: Small ConvNet with a residual add, pooling, and dropout
- Heads:
  - `digit` head: Dense(10, softmax), loss = categorical_crossentropy, metric = F1 (macro)
  - `language` head: Dense(1, sigmoid), loss = binary_crossentropy, metric = BinaryAccuracy

The training notebook configures common callbacks: EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, and TensorBoard.

## Quickstart

1. Environment

- Python 3.9+ recommended
- Packages you’ll need: numpy, pandas, matplotlib, seaborn, tensorflow, scipy, tqdm, scikit-learn, tensorflowjs
    - [Requirements.txt](./requirements.txt)

2. Datasets

- Place raw English MNIST and Kannada-MNIST under `datasets/english-mnist-dataset/` and `datasets/kannada-mnist-dataset/` (see the links in `datasets/README.md`).
- Convert to NumPy via the utilities in `utils/` or use the provided converted arrays:
  - `datasets/english_mnist/{train,test}.npy`
  - `datasets/kannada_mnist/{train,test}.npy`
  - `datasets/combined/{train,test}.npy` (used directly by the notebooks)

3. Train

- Open `training/train.ipynb` and run the cells.
- The notebook:
  - Loads `datasets/combined/{train,test}.npy`
  - Augments and normalizes images
  - Builds and trains the multi-head model
  - Logs to `training/logs/`
  - Saves: `multitask_model_best.h5` and `multitask_model_final.h5`
  - Optionally exports TFJS models

4. Monitor with TensorBoard

- Point TensorBoard at `training/logs/` (or the logs bundled under `models/*/logs/`).

5. Inference & evaluation

- Open `inference/inference.ipynb`:
  - Loads `datasets/combined/test.npy`
  - Converts images to 3-channel RGB and normalizes
  - Loads a saved model from `models/MPS/` or `models/CUDA/`
  - Evaluates on the test split
  - Prints a classification report and plots a confusion matrix for digit classification

## Export to TensorFlow.js

Two paths are demonstrated in `training/train.ipynb`:

- Layer model export: `tfjs.converters.save_keras_model(model, './model_tfjs_artefacts')`
- CLI converter examples:
  - `tensorflowjs_converter --input_format keras --output_format tfjs_layers_model multitask_model_final.h5 ./model_tfjs_layers`
  - `tensorflowjs_converter --input_format keras --output_format tfjs_graph_model multitask_model_final.h5 ./model_tfjs`

The repository includes ready-to-use TFJS artifacts under `models/*/model_tfjs_*`.

## Notes on hardware

- macOS/Apple Silicon: Trained MPS variants are provided. TensorFlow will use the Metal backend when available.
- NVIDIA/CUDA: CUDA variants are provided. Ensure your local CUDA/TensorRT stack matches your TensorFlow version if you plan to retrain.

## Acknowledgments

- English MNIST: https://www.kaggle.com/datasets/hojjatk/mnist-dataset
- Kannada-MNIST: https://www.kaggle.com/competitions/Kannada-MNIST

Used strictly for learning and experimentation. See dataset links for original licenses/terms.