import numpy as np
import pandas as pd

# Load dataset
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
cols = ["sl", "sw", "pl", "pw", "species"]
df = pd.read_csv(url, names=cols).dropna()

X = df.iloc[:, :4].values

labels, y = np.unique(df["species"], return_inverse=True)

# Normalize
X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)

# Split
np.random.seed(42)
idx = np.random.permutation(len(X))
split = int(0.8 * len(X))

train = idx[:split]
test = idx[split:]

Xtr, Xte = X[train], X[test]
ytr, yte = y[train], y[test]

# KNN
k = 5

pred = []

for x in Xte:

    distances = np.sqrt(
        np.sum((Xtr - x) ** 2, axis=1)
    )

    nearest = np.argsort(distances)[:k]

    votes = np.bincount(
        ytr[nearest], minlength=len(labels)
    )

    pred.append(np.argmax(votes))

pred = np.array(pred)

# Results
print("KNN Accuracy:", np.mean(pred == yte))
print("Actual:", labels[yte[:10]])
print("Predicted:", labels[pred[:10]])