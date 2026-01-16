# CS 227 – Machine Learning Project
# Predicting Major Solar Flares Using SHARP Data
#
# This script:
# 1) Loads SHARP feature data (sorted by HARP and time)
# 2) Loads GOES flare events and keeps M/X flares
# 3) Builds a 24-hour-ahead binary label y (1 = M/X flare within next 24h)
# 4) Trains Logistic Regression (one method that we used pre-midterm)
# 5) Trains a NumPy Neural Network / MLP with weighted loss (a method that we used post-midterm)
#
# NOTE (labeling): NOAA active region IDs are not present in the SHARP CSV, so labeling uses a simplified approach described in the report.

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix


# -----------------------------
# Configuration
# -----------------------------
SAVE_LABELED_CSV = False          # Set True/False to save labeled data to CSV
LABELED_CSV_NAME = "sharp_with_labels.csv"

NN_HIDDEN = 64
NN_LR = 1e-3
NN_EPOCHS = 30
NN_BATCH = 1024
NN_SEED = 42
NN_THRESHOLD = 0.5               # default threshold for classification
THRESHOLD_SWEEP = False           # Set True/False to print a few threshold results


# -----------------------------
# NumPy Neural Network helpers
# -----------------------------
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def relu(z):
    return np.maximum(0.0, z)

def relu_grad(z):
    return (z > 0).astype(float)

def train_mlp_weighted(X, y, hidden=64, lr=1e-3, epochs=20, batch_size=1024, seed=42):
    """
    1-hidden-layer MLP trained with weighted binary cross-entropy to handle class imbalance.
    X: (n, d), y: (n,)
    Returns: (W1, b1, W2, b2)
    """
    rng = np.random.default_rng(seed)
    n, d = X.shape
    y = y.reshape(-1, 1).astype(float)

    # class weights based on training distribution
    pos = y.mean()
    w_pos = 0.5 / (pos + 1e-9)
    w_neg = 0.5 / (1.0 - pos + 1e-9)

    # initialize weights
    W1 = rng.normal(0, 0.1, size=(d, hidden))
    b1 = np.zeros(hidden)
    W2 = rng.normal(0, 0.1, size=(hidden, 1))
    b2 = np.zeros(1)

    for epoch in range(epochs):
        idx = rng.permutation(n)
        Xs, ys = X[idx], y[idx]
        total_loss = 0.0

        for i in range(0, n, batch_size):
            Xb = Xs[i:i+batch_size]
            yb = ys[i:i+batch_size]

            # forward pass
            z1 = Xb @ W1 + b1
            a1 = relu(z1)
            z2 = a1 @ W2 + b2
            p = sigmoid(z2)

            eps = 1e-9
            weights = np.where(yb == 1.0, w_pos, w_neg)

            # weighted binary cross entropy
            loss = -(weights * (yb*np.log(p+eps) + (1.0-yb)*np.log(1.0-p+eps))).mean()
            total_loss += loss * len(Xb)

            # backward pass                          shapes:
            dz2 = (weights * (p - yb)) / len(Xb)     # (batch, 1)
            dW2 = a1.T @ dz2                         # (hidden, 1)
            db2 = dz2.sum(axis=0)                    # (1,)

            da1 = dz2 @ W2.T                         # (batch, hidden)
            dz1 = da1 * relu_grad(z1)                # (batch, hidden)
            dW1 = Xb.T @ dz1                         # (d, hidden)
            db1 = dz1.sum(axis=0)                    # (hidden,)

            # gradient descent update
            W1 -= lr * dW1
            b1 -= lr * db1
            W2 -= lr * dW2
            b2 -= lr * db2

        print(f"NN Epoch {epoch+1}/{epochs}, loss={total_loss/n:.4f}")

    return (W1, b1, W2, b2)

def predict_mlp(X, params):
    """Returns probabilities p(y=1|x)."""
    W1, b1, W2, b2 = params
    z1 = X @ W1 + b1
    a1 = relu(z1)
    z2 = a1 @ W2 + b2
    p = sigmoid(z2).reshape(-1)
    return p


# -----------------------------
# Load and preprocess SHARP data
# -----------------------------
df = pd.read_csv("sharp_with_flares_sorted.csv")
df["T_REC"] = pd.to_datetime(df["T_REC"])

print("Loaded SHARP:", df.shape)
print("Time range:", df["T_REC"].min(), "to", df["T_REC"].max())
print("Number of HARPs:", df["harp"].nunique())

# -----------------------------
# Load and preprocess flare data
# -----------------------------
flares = pd.read_csv("GOES_dataset.csv")
flares["peak_time"] = pd.to_datetime(flares["peak_time"])
flares["flare_class_letter"] = flares["class"].astype(str).str[0]
mx_flares = flares[flares["flare_class_letter"].isin(["M", "X"])].copy()

print("Loaded GOES:", flares.shape)
print("M/X flares:", len(mx_flares))

# -----------------------------
# Label construction (24-hour horizon)
# -----------------------------
df["y"] = 0
HORIZON = np.timedelta64(24, "h")

flare_times = mx_flares["peak_time"].values.astype("datetime64[ns]")
flare_times.sort()

for harp, grp in df.groupby("harp", sort=False):
    t = grp["T_REC"].values.astype("datetime64[ns]")
    left = np.searchsorted(flare_times, t, side="right")
    right = np.searchsorted(flare_times, t + HORIZON, side="right")
    df.loc[grp.index, "y"] = (right > left).astype(int)

print("Label counts:\n", df["y"].value_counts())
print("Positive rate:", df["y"].mean())

if SAVE_LABELED_CSV:
    df.to_csv(LABELED_CSV_NAME, index=False)
    print(f"Saved {LABELED_CSV_NAME}")

# -----------------------------
# Feature matrix
# -----------------------------
exclude = {"harp", "frame", "T_REC", "y"}
feature_cols = [c for c in df.columns if c not in exclude]

X = df[feature_cols].values
y = df["y"].values.astype(int)

print("Number of features:", len(feature_cols))

# -----------------------------
# Imputation and scaling
# -----------------------------
imputer = SimpleImputer(strategy="median")
X_imp = imputer.fit_transform(X)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imp)

# free big intermediates
del X
del X_imp

# -----------------------------
# Train / test split by HARP (prevents leakage)
# -----------------------------
harps = df["harp"].unique()
harps_train, harps_test = train_test_split(harps, test_size=0.2, random_state=42)

train_mask = df["harp"].isin(harps_train).values
test_mask = df["harp"].isin(harps_test).values

X_train = X_scaled[train_mask]
y_train = y[train_mask]
X_test = X_scaled[test_mask]
y_test = y[test_mask]

print("Train size:", X_train.shape, "Test size:", X_test.shape)
print("Train positive rate:", y_train.mean())
print("Test positive rate:", y_test.mean())

# free big array
del X_scaled

# -----------------------------
# Logistic Regression
# -----------------------------
logreg = LogisticRegression(max_iter=2000, class_weight="balanced")
logreg.fit(X_train, y_train)

y_pred_lr = logreg.predict(X_test)

print("\n=== Logistic Regression Results ===")
print("Confusion matrix:\n", confusion_matrix(y_test, y_pred_lr))
print("\nClassification report:\n", classification_report(y_test, y_pred_lr, digits=3))

# Feature importance
coef = logreg.coef_.reshape(-1)
feat_imp = sorted(zip(feature_cols, coef), key=lambda x: abs(x[1]), reverse=True)

print("\nTop 10 features by |LR coefficient|:")
for name, w in feat_imp[:10]:
    print(f"{name}: {w}")

# -----------------------------
# NumPy Neural Network
# -----------------------------
print("\n=== Neural Network (NumPy MLP) Training ===")
params = train_mlp_weighted(
    X_train, y_train,
    hidden=NN_HIDDEN,
    lr=NN_LR,
    epochs=NN_EPOCHS,
    batch_size=NN_BATCH,
    seed=NN_SEED
)

y_prob_nn = predict_mlp(X_test, params)
y_pred_nn = (y_prob_nn >= NN_THRESHOLD).astype(int)

print(f"\n=== Neural Network Results (threshold={NN_THRESHOLD}) ===")
print("Confusion matrix:\n", confusion_matrix(y_test, y_pred_nn))
print("\nClassification report:\n", classification_report(y_test, y_pred_nn, digits=3))

if THRESHOLD_SWEEP:
    print("\n=== NN Threshold Sweep (for precision/recall trade-off) ===")
    for thr in [0.5, 0.3, 0.2]:
        y_pred_thr = (y_prob_nn >= thr).astype(int)
        print(f"\nThreshold: {thr}")
        print(classification_report(y_test, y_pred_thr, digits=3))
