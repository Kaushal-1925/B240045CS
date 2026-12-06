import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

X_train = train_df.iloc[:, :-1].values
y_train = train_df.iloc[:, -1].values
X_test = test_df.iloc[:, :-1].values
y_test = test_df.iloc[:, -1].values

classes = np.unique(y_train)
mean = {}
var = {}
prior = {}

for c in classes:
    X_c = X_train[y_train == c]
    mean[c] = np.mean(X_c, axis=0)
    var[c] = np.var(X_c, axis=0) + 1e-9
    prior[c] = len(X_c) / len(X_train)

y_pred = []
for x in X_test:
    posteriors = []
    for c in classes:
        prior_c = np.log(prior[c])
        likelihood = -0.5 * np.sum(np.log(2 * np.pi * var[c]) + ((x - mean[c]) ** 2) / var[c])
        posteriors.append(prior_c + likelihood)
    y_pred.append(classes[np.argmax(posteriors)])

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, average='macro'))
print("Recall:", recall_score(y_test, y_pred, average='macro'))
print("F1 Score:", f1_score(y_test, y_pred, average='macro'))
