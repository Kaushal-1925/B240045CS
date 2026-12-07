import numpy as np
import pandas as pd

# Load dataset
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
cols = ["sl", "sw", "pl", "pw", "species"]
df = pd.read_csv(url, names=cols).dropna()

X = df.iloc[:, :4].values

labels, y = np.unique(df["species"], return_inverse=True)
n_classes = len(labels)

# Split
np.random.seed(42)
idx = np.random.permutation(len(X))
split = int(0.8 * len(X))

train = idx[:split]
test = idx[split:]

Xtr, Xte = X[train], X[test]
ytr, yte = y[train], y[test]

# Decision stump prediction
def stump_predict(X, feature, threshold, left_class, right_class):

    return np.where(
        X[:, feature] <= threshold,
        left_class,
        right_class
    )

# Find best stump
def best_stump(X, y, weights):

    best_error = float("inf")
    best_stump = None

    for j in range(X.shape[1]):

        for threshold in np.unique(X[:, j]):

            left = X[:, j] <= threshold

            for lc in range(n_classes):

                for rc in range(n_classes):

                    pred = np.where(left, lc, rc)

                    error = np.sum(weights[pred != y])

                    if error < best_error:

                        best_error = error

                        best_stump = (
                            j, threshold, lc, rc
                        )

    return best_error, best_stump

# Initialize weights
weights = np.ones(len(Xtr)) / len(Xtr)

models = []
rounds = 30

# Training
for epoch in range(rounds):

    error, stump = best_stump(Xtr, ytr, weights)

    # Avoid division by zero
    error = np.clip(error, 1e-10, 1 - 1e-10)

    # Stop if weak learner is not better than random
    if error >= 1 - 1/n_classes:
        break

    alpha = np.log((1 - error) / error) + np.log(n_classes - 1)

    pred = stump_predict(Xtr, *stump)

    # Update sample weights
    weights *= np.exp(alpha * (pred != ytr))

    weights /= weights.sum()

    models.append((stump, alpha))

# Prediction
scores = np.zeros((len(Xte), n_classes))

for stump, alpha in models:

    pred = stump_predict(Xte, *stump)

    scores[np.arange(len(Xte)), pred] += alpha

pred = np.argmax(scores, axis=1)

# Results
print("AdaBoost Rounds:", len(models))
print("AdaBoost Accuracy:", np.mean(pred == yte))
print("Actual:", labels[yte[:10]])
print("Predicted:", labels[pred[:10]])