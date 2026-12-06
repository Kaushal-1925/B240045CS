import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

X_train = train_df.iloc[:, :-1].values
y_train = np.where(train_df.iloc[:, -1].values <= 0, -1, 1)

X_test = test_df.iloc[:, :-1].values
y_test = np.where(test_df.iloc[:, -1].values <= 0, -1, 1)

sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

def train_svm(X, y, C, lr=0.001, epochs=500):
    w = np.zeros(X.shape[1])
    b = 0
    for _ in range(epochs):
        for i in range(len(X)):
            if y[i] * (X[i] @ w + b) >= 1:
                w -= lr * w
            else:
                w -= lr * (w - C * y[i] * X[i])
                b += lr * C * y[i]
    return w, b

w, b = train_svm(X_train, y_train, C=1.0)
y_pred = np.sign(X_test @ w + b)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, average='macro'))
print("Recall:", recall_score(y_test, y_pred, average='macro'))
print("F1 Score:", f1_score(y_test, y_pred, average='macro'))

C_values = [0.01, 0.1, 1, 10, 100]
accuracies = []

for c in C_values:
    wc, bc = train_svm(X_train, y_train, C=c)
    accuracies.append(accuracy_score(y_test, np.sign(X_test @ wc + bc)))

print("\nOptimal C:", C_values[np.argmax(accuracies)], "| Best Accuracy:", max(accuracies))
plt.plot(C_values, accuracies, marker='o')
plt.xscale('log')
plt.xlabel("Value of C")
plt.ylabel("Accuracy")
plt.title("Effect of C on Manual SVM")
plt.show()
