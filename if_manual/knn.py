import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris, make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def knn_predict(X_train, y_train, X_test, k):
    preds = []
    for x in X_test:
        dists = np.sqrt(np.sum((X_train - x) ** 2, axis=1))
        k_idx = np.argsort(dists)[:k]
        k_labels = y_train[k_idx]
        preds.append(np.bincount(k_labels).argmax())
    return np.array(preds)

iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(iris.data, iris.target, test_size=0.3, random_state=42)

sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

y_pred = knn_predict(X_train, y_train, X_test, k=5)

print("Correctly Classified:")
for i in range(len(y_test)):
    if y_test[i] == y_pred[i]:
        print("Actual:", y_test[i], "| Predicted:", y_pred[i])

print("\nIncorrectly Classified:")
for i in range(len(y_test)):
    if y_test[i] != y_pred[i]:
        print("Actual:", y_test[i], "| Predicted:", y_pred[i])

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, average='macro'))
print("Recall:", recall_score(y_test, y_pred, average='macro'))
print("F1 Score:", f1_score(y_test, y_pred, average='macro'))

k_values = range(1, 21)
accuracies = [accuracy_score(y_test, knn_predict(X_train, y_train, X_test, k)) for k in k_values]

print("\nOptimal k:", k_values[np.argmax(accuracies)], "| Best Accuracy:", max(accuracies))
plt.plot(k_values, accuracies, marker='o')
plt.xlabel("k")
plt.ylabel("Accuracy")
plt.title("Effect of k on k-NN")
plt.show()

feature_counts = [2, 5, 10, 20, 50, 100]
feat_acc = []
for f in feature_counts:
    Xs, ys = make_classification(n_samples=300, n_features=f, n_informative=2, n_redundant=0, random_state=42)
    X_tr, X_te, y_tr, y_te = train_test_split(Xs, ys, test_size=0.3, random_state=42)
    X_tr, X_te = sc.fit_transform(X_tr), sc.transform(X_te)
    feat_acc.append(accuracy_score(y_te, knn_predict(X_tr, y_tr, X_te, 5)))

plt.plot(feature_counts, feat_acc, marker='o', color='red')
plt.xlabel("Number of Features")
plt.ylabel("Accuracy")
plt.title("Effect of Features on k-NN")
plt.show()
