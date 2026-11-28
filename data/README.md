# Dataset: Breast Cancer Wisconsin (Diagnostic)

**File:** `breast_cancer_wisconsin.csv`

## Source
- Wolberg, W., Mangasarian, O., Street, N., Street, W. (1995). *Breast Cancer Wisconsin (Diagnostic)*. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B
- Page: https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic
- Loaded in this project with `sklearn.datasets.load_breast_cancer()`.

## Licence
Released under CC BY 4.0. Attribution to the authors above is required.

## Contents
- 569 samples, 30 numeric features: the mean, standard error and worst value of 10 nucleus measurements (radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension).
- The features are computed from digitized images of fine needle aspirates of breast masses. They are image-derived measurements, not raw patient records or laboratory results.
- Labels: 212 malignant, 357 benign.

## Columns added by this project
- `target`: sklearn encoding, **0 = malignant, 1 = benign**.
- `diagnosis`: the same label as text (`malignant` / `benign`).

## Use
Educational purposes only (AI4009 Generative AI project). Not for diagnosis or clinical decisions.