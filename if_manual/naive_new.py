import numpy as np
import pandas as pd

# Load dataset
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
cols = ["sl", "sw", "pl", "pw", "species"]
df = pd.read_csv(url, names=cols).dropna()

X = df.iloc[:, :4].values

labels, y = np.unique(df["species"], return_inverse=True)

# Split
np.random.seed(42)
idx = np.random.permutation(len(X))
split = int(0.8 * len(X))

train = idx[:split]
test = idx[split:]

Xtr, Xte = X[train], X[test]
ytr, yte = y[train], y[test]

classes = np.unique(ytr)

means = []
variances = []
priors = []

# Calculate mean, variance and prior
for c in classes:

    xc = Xtr[ytr == c]

    means.append(xc.mean(axis=0))

    variances.append(xc.var(axis=0) + 1e-9)

    priors.append(len(xc) / len(Xtr))

means = np.array(means)
variances = np.array(variances)
priors = np.array(priors)

# Calculate probabilities
probabilities = []

for i, c in enumerate(classes):

    p = -0.5 * np.sum(
        np.log(2 * np.pi * variances[i]) +
        ((Xte - means[i]) ** 2) / variances[i],
        axis=1
    )

    p += np.log(priors[i])

    probabilities.append(p)

probabilities = np.array(probabilities).T

# Prediction
pred = classes[np.argmax(probabilities, axis=1)]

# Results
print("Naive Bayes Accuracy:", np.mean(pred == yte))
print("Actual:", labels[yte[:10]])
print("Predicted:", labels[pred[:10]])