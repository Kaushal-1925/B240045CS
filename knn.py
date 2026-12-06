import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris, make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# PART (a) - simple implementation
iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(iris.data, iris.target, test_size=0.3, random_state=42)

sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
y_pred = knn.predict(X_test)

print("--- PART (a) ---")
print("Correctly Classified Instances:")
for i in range(len(y_test)):
    if y_test[i] == y_pred[i]:
        print("Sample:", X_test[i], "| Actual:", y_test[i], "| Predicted:", y_pred[i])

print("\nIncorrectly Classified Instances:")
for i in range(len(y_test)):
    if y_test[i] != y_pred[i]:
        print("Sample:", X_test[i], "| Actual:", y_test[i], "| Predicted:", y_pred[i])

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, average='macro'))
print("Recall:", recall_score(y_test, y_pred, average='macro'))
print("F1 Score:", f1_score(y_test, y_pred, average='macro'))

# PART (b) - effect of k
print("\n--- PART (b) ---")
k_values = range(1, 21)
accuracies = []

for k in k_values:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    accuracies.append(accuracy_score(y_test, model.predict(X_test)))

best_k = k_values[np.argmax(accuracies)]
print("Optimal k:", best_k, "| Best Accuracy:", max(accuracies))

plt.plot(k_values, accuracies, marker='o')
plt.xlabel("Value of k")
plt.ylabel("Accuracy")
plt.title("Effect of k on k-NN Accuracy")
plt.show()

# PART (c) - effect of increasing number of features
print("\n--- PART (c) ---")
feature_counts = [2, 5, 10, 20, 50, 100]
feat_accuracies = []

for f in feature_counts:
    X_syn, y_syn = make_classification(n_samples=300, n_features=f, n_informative=2, n_redundant=0, random_state=42)
    X_tr, X_te, y_tr, y_te = train_test_split(X_syn, y_syn, test_size=0.3, random_state=42)

    X_tr = sc.fit_transform(X_tr)
    X_te = sc.transform(X_te)

    model = KNeighborsClassifier(n_neighbors=5)
    model.fit(X_tr, y_tr)
    acc = accuracy_score(y_te, model.predict(X_te))
    feat_accuracies.append(acc)
    print("Features:", f, "| Accuracy:", acc)

plt.plot(feature_counts, feat_accuracies, marker='o', color='red')
plt.xlabel("Number of Features")
plt.ylabel("Accuracy")
plt.title("Effect of Increasing Features on k-NN (Curse of Dimensionality)")
plt.show()




# df = pd.read_csv("data.csv")
# X = df.iloc[:, :-1].values
# y = df.iloc[:, -1].values
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)