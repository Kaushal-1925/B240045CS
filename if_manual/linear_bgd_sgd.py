import numpy as np
import pandas as pd

# Load dataset
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
cols = ["sl", "sw", "pl", "pw", "species"]
df = pd.read_csv(url, names=cols).dropna()

X = df[["sl", "sw", "pw"]].values
y = df[["pl"]].values

# Standardization
xm = X.mean(axis=0)
xs = X.std(axis=0)
ym = y.mean()
ys = y.std()

X = (X - xm) / (xs + 1e-8)
y = (y - ym) / (ys + 1e-8)

# Add bias
X = np.c_[np.ones(len(X)), X]

# Train-test split
np.random.seed(42)
idx = np.random.permutation(len(X))
split = int(0.8 * len(X))

train = idx[:split]
test = idx[split:]

Xtr, Xte = X[train], X[test]
ytr, yte = y[train], y[test]

# ---------------- BGD ----------------

w_bgd = np.zeros((X.shape[1], 1))

lr = 0.03
epochs = 3000

for epoch in range(epochs):

    error = Xtr @ w_bgd - ytr

    gradient = Xtr.T @ error / len(Xtr)

    w_bgd -= lr * gradient

pred_bgd = Xte @ w_bgd

# ---------------- SGD ----------------

w_sgd = np.zeros((X.shape[1], 1))

lr = 0.01
epochs = 300

for epoch in range(epochs):

    order = np.random.permutation(len(Xtr))

    for i in order:

        xi = Xtr[i:i+1]
        yi = ytr[i:i+1]

        error = xi @ w_sgd - yi

        gradient = xi.T @ error

        w_sgd -= lr * gradient

pred_sgd = Xte @ w_sgd

# Convert to original scale
actual = yte * ys + ym
pred_bgd = pred_bgd * ys + ym
pred_sgd = pred_sgd * ys + ym

# Results
print("BGD MSE:", np.mean((actual - pred_bgd) ** 2))
print("SGD MSE:", np.mean((actual - pred_sgd) ** 2))

print("Actual:", actual[:5].ravel())
print("BGD Predictions:", pred_bgd[:5].ravel())
print("SGD Predictions:", pred_sgd[:5].ravel())