import numpy as np
import pandas as pd

# Load dataset
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
cols = ["sl", "sw", "pl", "pw", "species"]
df = pd.read_csv(url, names=cols).dropna()

X = df.iloc[:, :4].values

labels, y = np.unique(
    df["species"].values, return_inverse=True
)

Y = np.eye(len(labels))[y]

# Standardization
X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)

# Add bias
X = np.c_[np.ones(len(X)), X]

# Train-test split
np.random.seed(42)
idx = np.random.permutation(len(X))
split = int(0.8 * len(X))

train = idx[:split]
test = idx[split:]

Xtr, Xte = X[train], X[test]
Ytr, yte = Y[train], y[test]

# ---------------- BGD ----------------

W_bgd = np.zeros((X.shape[1], len(labels)))

lr = 0.05
epochs = 3000

for epoch in range(epochs):

    Z = Xtr @ W_bgd

    Z = Z - np.max(Z, axis=1, keepdims=True)

    exp_Z = np.exp(Z)

    P = exp_Z / np.sum(exp_Z, axis=1, keepdims=True)

    gradient = Xtr.T @ (P - Ytr) / len(Xtr)

    W_bgd -= lr * gradient

Z = Xte @ W_bgd
Z -= np.max(Z, axis=1, keepdims=True)

P = np.exp(Z) / np.sum(np.exp(Z), axis=1, keepdims=True)

pred_bgd = np.argmax(P, axis=1)

# ---------------- SGD ----------------

W_sgd = np.zeros((X.shape[1], len(labels)))

lr = 0.01
epochs = 300

for epoch in range(epochs):

    order = np.random.permutation(len(Xtr))

    for i in order:

        xi = Xtr[i:i+1]
        yi = Ytr[i:i+1]

        Z = xi @ W_sgd
        Z -= np.max(Z, axis=1, keepdims=True)

        exp_Z = np.exp(Z)
        P = exp_Z / np.sum(exp_Z, axis=1, keepdims=True)

        gradient = xi.T @ (P - yi)

        W_sgd -= lr * gradient

Z = Xte @ W_sgd
Z -= np.max(Z, axis=1, keepdims=True)

P = np.exp(Z) / np.sum(np.exp(Z), axis=1, keepdims=True)

pred_sgd = np.argmax(P, axis=1)

# Results
print("BGD Accuracy:", np.mean(pred_bgd == yte))
print("SGD Accuracy:", np.mean(pred_sgd == yte))

print("Actual:", labels[yte[:10]])
print("BGD Predictions:", labels[pred_bgd[:10]])
print("SGD Predictions:", labels[pred_sgd[:10]])