# Machine Learning–Based Solar Flare Prediction

This project implements an end-to-end machine learning pipeline to predict whether a major solar flare (M/X-class) will occur within the next 24 hours, using magnetic field features from NASA’s SHARP (Space-weather HMI Active Region Patch) dataset.

## Methods

- Logistic Regression (scikit-learn) 
  Class-balanced baseline model used for interpretability and comparison.

- Neural Network (NumPy MLP)  
  One-hidden-layer feedforward neural network implemented from scratch and trained using weighted binary cross-entropy to handle class imbalance.

## Datasets

- SHARP magnetic field features (converted from HDF5 to CSV):  
  `sharp_with_flares_sorted.csv`  
- GOES solar flare event catalog:  
  `GOES_dataset.csv`

The SHARP dataset is large and therefore not stored directly in the repository.

Download the SHARP dataset from:  
University of Michigan Deep Blue Data  
https://deepblue.lib.umich.edu/data/concern/data_sets/6w924c02q

## How to Run

1) Unzip the SHARP dataset:
```bash
unzip sharp_with_flares_sorted.csv.zip
```

2) Create and activate a virtual environment (recommended):
```bash
python -m venv .venv
source .venv/bin/activate   # macOS/Linux
# .venv\Scripts\activate    # Windows PowerShell
```

3) Install dependencies:
```bash
pip install -r requirements.txt
```

4) Run the program:
```bash
python flare_prediction.py
```

