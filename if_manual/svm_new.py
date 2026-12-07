import numpy as np
import pandas as pd

# Load dataset
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
cols = ["sl", "sw", "pl", "pw", "species"]
df = pd.read_csv(url, names=cols).dropna()

X = df.iloc[:, :4].values

labels, y = np.unique(df["species"], return_inverse=True)

# Standardization
X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)

# Add bias
X = np.c_[np.ones(len(X)), X]

# Split
np.random.seed(42)
idx = np.random.permutation(len(X))
split = int(0.8 * len(X))

train = idx[:split]
test = idx[split:]

Xtr, Xte = X[train], X[test]
ytr, yte = y[train], y[test]

# Initialize weights
W = np.zeros((X.shape[1], len(labels)))

lr = 0.01
reg = 0.01
epochs = 3000

# Training
for epoch in range(epochs):

    scores = Xtr @ W

    gradient = reg * W

    for c in range(len(labels)):

        target = np.where(ytr == c, 1, -1)

        margin = 1 - target * scores[:, c]

        active = margin > 0

        gradient[:, c] -= (
            Xtr[active].T @ target[active]
        ) / len(Xtr)

    W -= lr * gradient

# Prediction
pred = np.argmax(Xte @ W, axis=1)

# Results
print("SVM Accuracy:", np.mean(pred == yte))
print("Actual:", labels[yte[:10]])
print("Predicted:", labels[pred[:10]])