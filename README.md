# Handwritten Digit Recognition with SGD

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)

## Overview

A multiclass machine learning project that recognizes handwritten digits from the MNIST dataset using a Stochastic Gradient Descent (SGD) classifier. The project explores image preprocessing, model evaluation, hyperparameter optimization and visual analysis of classification errors using scikit-learn.

[View the Jupyter notebook](Handwritten_Digit_Recognition.ipynb)

## Dataset

The notebook retrieves MNIST (`mnist_784`, version 1) from OpenML using `fetch_openml`.

| Property | Value |
|---|---|
| Images | 70,000 |
| Image dimensions | 28 × 28 pixels |
| Input features | 784 |
| Classes | 10 (digits 0–9) |
| Pixel representation | Grayscale |

## Technology Stack

- Python and Jupyter Notebook
- NumPy — numerical operations and image reshaping
- scikit-learn — preprocessing, SGD classification, cross-validation, calibration and evaluation
- SciPy — hyperparameter sampling distributions
- Matplotlib — image grids, confusion matrices and evaluation curves

## Machine Learning Workflow

```mermaid
flowchart TD
    A[Load MNIST] --> B[Explore handwritten images]
    B --> C[Convert labels and scale features]
    C --> D[Train multiclass SGD classifier]
    D --> E[Cross-validation and error analysis]
    E --> F[Separate train-test ROC experiment]
    F --> G[Baseline and randomized hyperparameter search]
    G --> H[Evaluate test predictions]
    H --> I[Visualize misclassified digits]
```

## Implementation

### Data Exploration and Preprocessing

- Display individual handwritten digits and a grid of the first 100 images.
- Convert string labels into integer class labels.
- Standardize pixel features using `StandardScaler`.
- Use stratified splits to preserve class proportions.

The notebook includes several experimental splits:

| Experiment | Training images | Test images |
|---|---:|---:|
| Preliminary exploratory split | 20,000 | 10,000 |
| Initial classifier evaluation | 56,000 | 14,000 |
| ROC and tuning experiments | 52,500 | 17,500 |

The preliminary split leaves the middle 40,000 images unused and is replaced in subsequent experiments.

### Multiclass Classification

The initial model uses `SGDClassifier` with `max_iter=5000`, `tol=1e-3` and `random_state=42`. It learns to classify all ten digit classes using flattened pixel features.

### Model Evaluation

- Three-fold cross-validation
- Confusion matrix and normalized error matrix
- Per-class precision, recall and F1-score
- Precision–recall threshold analysis for digit 5
- Multiclass one-vs-rest ROC-AUC
- Sigmoid probability calibration with `CalibratedClassifierCV`

### Hyperparameter Optimization

A baseline pipeline combines `StandardScaler` with `SGDClassifier`. A second pipeline uses early stopping and `RandomizedSearchCV` with 24 sampled configurations and two-fold cross-validation.

To reduce computational cost, search and final refitting use a randomly selected 30% training subset (15,750 images).

| Hyperparameter | Search space |
|---|---|
| Loss | `hinge`, `squared_hinge` |
| Penalty | `l2`, `elasticnet` |
| Alpha | Log-uniform from 1e-6 to 1e-2 |
| Tolerance | Log-uniform from 1e-5 to 1e-2 |
| Maximum iterations | 1000 |

Recorded best configuration:

```python
{
    "loss": "squared_hinge",
    "penalty": "l2",
    "alpha": 0.0002463768595899747,
    "tol": 0.000018427970406864546,
    "max_iter": 1000
}
```

## Results

All figures below come from the original notebook's saved outputs.

| Metric | Recorded result |
|---|---:|
| Initial mean three-fold CV accuracy | 90.38% |
| Weighted ROC-AUC (separate calibrated model) | 0.9888 |
| Micro ROC-AUC (separate calibrated model) | 0.9896 |
| Precision at selected digit-5 threshold | 90.01% |
| Recall at selected digit-5 threshold | 72.42% |
| Best subset CV accuracy | 90.07% |
| Baseline test accuracy | 88.69% |
| Tuned test accuracy | 90.15% |
| Tuned macro F1-score (rounded report) | 0.90 |

The saved tuning output reports an improvement of approximately 1.47 percentage points before rounding. Both models use the same test split, but the baseline trains on the full training set while the tuned model trains on a subset. Therefore, this is not a controlled comparison of hyperparameters alone.

The ROC-AUC results belong to a separate calibrated SGD experiment, not the tuned classifier.

## Visualizations

The notebook includes sample digit images, a 100-image grid, confusion matrices, precision–recall curves, a multiclass ROC curve, 16 randomly selected test predictions and up to 16 misclassified examples.

## Getting Started

### Requirements

Install Python and the required libraries:

```bash
python -m pip install numpy scipy scikit-learn matplotlib jupyter
```

### Run the notebook

Download or clone the repository, open a terminal in its directory and run:

```bash
jupyter notebook Handwritten_Digit_Recognition.ipynb
```

Execute the cells in order. An internet connection is required for the initial MNIST download. Cross-validation and hyperparameter search can be computationally intensive. Exact package versions were not provided; results and runtime may vary by environment.

## Repository Structure

```text
.
├── Handwritten_Digit_Recognition.ipynb
└── README.md
```

This layout shows the two project files prepared here; the repository may contain additional files.

## Limitations and Future Improvements

- Fit preprocessing within training folds throughout the initial experiment to avoid leakage from scaling before splitting.
- Use consistently scaled inputs for individual sample predictions.
- Compare baseline and tuned models using identical training sizes and consistent splits.
- Move scaling into the calibration pipeline for fold-local preprocessing.
- Explore nonlinear classifiers or convolutional neural networks as future experiments.

The original model code and saved outputs have been preserved. This documentation revision has not rerun training or independently reproduced the metrics.

## Author

Maya Halabi

[GitHub profile](https://github.com/mayahalabi)
