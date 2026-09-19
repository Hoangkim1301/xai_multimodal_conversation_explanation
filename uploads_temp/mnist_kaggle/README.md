# Kaggle MNIST image model

This directory contains the reproducible build source for a SIMXAI picture
classifier. The source dataset is [MNIST in CSV on Kaggle](https://www.kaggle.com/datasets/oddrationale/mnist-in-csv), which provides `mnist_train.csv` and `mnist_test.csv` with a label plus 784 pixel values per row. The dataset page identifies the dataset license as CC0.

The training script downloads the public archive without credentials, selects a
deterministic balanced subset, trains a small eager PyTorch CNN, and writes a
TorchScript model plus digit-1 and digit-9 PNG fixtures. The model contract is:

- input: one grayscale channel, 28x28 pixels;
- pixel scaling: 0-255 to 0-1;
- normalization: mean `0.1307`, standard deviation `0.3081`;
- output: ten classes, labels `0` through `9`.

From the repository root, reproduce the local artifact with:

```powershell
python uploads_temp/mnist_kaggle/train_mnist_image_model.py --output-dir uploads_temp/mnist_kaggle --train-per-class 500 --test-per-class 100
```

Generated archives, models, CSVs, and images are local runtime artifacts and
are intentionally not committed.
