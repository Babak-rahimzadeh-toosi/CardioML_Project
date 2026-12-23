"""
Heart Disease Classification Using Four Machine Learning Algorithms

This program implements four machine learning classification algorithms
to predict the presence of heart disease.
"""
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn import model_selection
from sklearn import preprocessing
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import jaccard_score
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.metrics import fbeta_score
from sklearn.metrics import log_loss
from sklearn.metrics import accuracy_score
import itertools
from io import StringIO
from sklearn import tree
import pydotplus
import matplotlib.image as mpimg


def plot_confusion_matrix(cm, classes, normalize=False,
                          title="Confusion Matrix", cmap=plt.cm.Blues):
    """
    Plot a confusion matrix.

    Parameters
    ----------
    cm : array-like
        Confusion matrix.
    classes : list
        Class labels.
    normalize : bool, default=False
        Normalize the confusion matrix.
    title : str, default="Confusion Matrix"
        Plot title.
    cmap : Colormap, default=plt.cm.Blues
        Colormap for the plot.

    Returns
    -------
    None
    """
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:np.newaxis]
        print("Normalized Confusion Matrix")

    else:
        print("Confusion Matrix, Without Normalized")

    plt.imshow(cm, interpolation='nearest', cmap=cmap)
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)

    fmt = ".2f" if normalize else "d"
    thresh = cm.max() / 2

    for i, j in itertools.product(
            range(cm.shape[0]),
            range(cm.shape[1])
    ):
        plt.text(j, i, format(cm[i, j], fmt),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")

    plt.tight_layout()
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.show()


df = pd.read_csv(r"data\heart.csv")

pd.set_option("display.float_format", lambda x: f"{x:.2f}")

print(df.head())
print(df.tail())
print(df.describe())

print(df.shape)
print(df.ndim)
print(df.dtypes)

df = df.apply(pd.to_numeric, errors="coerce")
df = df.dropna()
df["output"] = df["output"].astype(int)

feature_names = df.drop(columns="output").columns.astype(str)

x = np.asanyarray(df[["age", "sex", "cp", "trtbps", "chol", "fbs",
                      "restecg", "thalachh", "exng", "oldpeak",
                      "slp", "caa", "thall"]])
y = np.asanyarray(df["output"])

x_train, x_test, y_train, y_test = model_selection.train_test_split(
    x, y, test_size=0.2, random_state=1)

scaler = preprocessing.StandardScaler()
scaler.fit(x_train)

print("mean:", scaler.mean_)
print("std:", scaler.scale_)

x_train_normalized = scaler.transform(x_train)
x_test_normalized = scaler.transform(x_test)

logistic_model = LogisticRegression(alpha=100, solver="lbfgs")
logistic_model.fit(x_train_normalized, y_train)
logistic_predictions = logistic_model.predict(x_test_normalized)
logistic_predictions_prob = logistic_model.predict_proba(x_test_normalized)

print("Actual: ", y_test[:10])
print("Predicted: ", logistic_predictions[:10])
print("Predicted_Probability:\n", logistic_predictions_prob[:10])

jaccard_1 = jaccard_score(y_test, logistic_predictions, pos_label=1)
jaccard_0 = jaccard_score(y_test, logistic_predictions, pos_label=0)

print(f"Jaccard Score (Class 1): {jaccard_1:.4f}")
print(f"Jaccard Score (Class 0): {jaccard_0:.4f}")

cm = confusion_matrix(y_test, logistic_predictions, labels=[1, 0])
np.printoptions(precision=2)

plot_confusion_matrix(cm, ['Heart Disease', 'Not Heart Disease'])
print(classification_report(y_test, logistic_predictions))

print("beta = 0.5: ", fbeta_score(y_test, logistic_predictions, beta=0.5))
print("beta = 2: ", fbeta_score(y_test, logistic_predictions, beta=2))
print("log_loss: ", log_loss(y_test, logistic_predictions_prob))

ax = df[df["output"] == 1][0:10].plot(kind="scatter", x="oldpeak", y="output", color="blue")
df[df["output"] == 0][0:10].plot(kind="scatter", x="oldpeak", y="output", color="yellow", ax=ax)

plt.title("Heart Disease Distribution by ST Depression")
plt.xlabel("ST Depression (Oldpeak)")
plt.ylabel("Heart Disease (0 = No, 1 = Yes)")
plt.grid(
    visible=False
)

plt.tight_layout()
plt.show()

svm_model = SVC(kernel="linear")
svm_model.fit(x_train, y_train)
svm_predictions = svm_model.predict(x_test)

print("Actual: ", y_test[:10])
print("Predicted: ", svm_predictions[:10])

jaccard_1 = jaccard_score(y_test, svm_predictions, pos_label=1)
jaccard_0 = jaccard_score(y_test, svm_predictions, pos_label=0)

print(f"Jaccard Score (Class 1): {jaccard_1:.4f}")
print(f"Jaccard Score (Class 0): {jaccard_0:.4f}")

cm = confusion_matrix(y_test, svm_predictions, labels=[1, 0])
np.printoptions(precision=2)

plot_confusion_matrix(cm, classes=['Heart Disease', 'Not Heart Disease'])
print(classification_report(y_test, svm_predictions))

print("beta = 0.5: ", fbeta_score(y_test, svm_predictions, beta=0.5))
print("beta = 2: ", fbeta_score(y_test, svm_predictions, beta=2))

ks = 10
mean_acc = np.zeros(ks - 1)
std_acc = np.zeros(ks - 1)

for k in range(1, ks):
    knn_model = KNeighborsClassifier(n_neighbors=k)
    knn_model.fit(x_train_normalized, y_train)
    knn_predictions = knn_model.predict(x_test_normalized)

    mean_acc[k - 1] = accuracy_score(y_test, knn_predictions)
    std_acc[k - 1] = np.std(knn_predictions == y_test) / np.sqrt(knn_predictions.shape[0])

print("the best accuracy: ", mean_acc.max(), "with k=", mean_acc.argmax() + 1)

plt.plot(range(1, ks), mean_acc, "-g")

plt.fill_between(
    range(1, ks),
    mean_acc - 1 * std_acc,
    mean_acc + 1 * std_acc,
    alpha=0.1
)

plt.fill_between(
    range(1, ks),
    mean_acc - 3 * std_acc,
    mean_acc + 3 * std_acc,
    alpha=0.1
)

plt.legend(('Accuracy', "+/-1xstd", "+/-3xstd"))
plt.xlabel("noumber of Neighbours(k)")
plt.ylabel("Accuracy")
plt.tight_layout()
plt.show()


decision_tree_model = DecisionTreeClassifier(criterion="entropy", max_depth=4)
decision_tree_model.fit(x_train, y_train)
decision_tree_predictions = decision_tree_model.predict(x_test)

print("Actual: ", y_test[:10])
print("Predicted: ", decision_tree_predictions[:10])

decision_tree_acc = accuracy_score(y_test, decision_tree_predictions)
print(f"Decision Tree Accuracy: {decision_tree_acc:.4f}")

dot_data = StringIO()
filename = "Heart_Disease.png"

out = tree.export_graphviz(
    decision_tree_model,
    feature_names=feature_names,
    out_file=dot_data,
    class_names=["Heart Disease", "Not Heart Disease"],
    filled=True,
    rounded=True,
)

graph = pydotplus.graph_from_dot_data(dot_data.getvalue())
graph.write_png(filename)

img = mpimg.imread(filename)

plt.figure(figsize=(20, 12))
plt.imshow(img)
plt.axis("off")
plt.show()
