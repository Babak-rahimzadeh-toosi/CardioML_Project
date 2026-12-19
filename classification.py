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
from sklearn.metrics import jaccard_score
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.metrics import fbeta_score
from sklearn.metrics import log_loss
import itertools


def plot_confusion_matrix(cm, classes, normalize=False, title="Confusion Matrix", cmap=plt.cm.Blues):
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

ss = preprocessing.StandardScaler()
ss.fit(x_train)

print("mean:", ss.mean_)
print("std:", ss.scale_)

x_train = ss.transform(x_train)
x_test = ss.transform(x_test)

model = LogisticRegression(alpha=100, solver="lbfgs")
model.fit(x_train, y_train)
y_pred = model.predict(x_test)
y_pred_prob = model.predict_proba(x_test)

print("Actual: ", y_test[:10])
print("Predicted: ", y_pred[:10])
print("Predicted_Probability:\n", y_pred_prob[:10])

jaccard_1 = jaccard_score(y_test, y_pred, pos_label=1)
jaccard_0 = jaccard_score(y_test, y_pred, pos_label=0)

print(f"Jaccard Score (Class 1): {jaccard_1:.4f}")
print(f"Jaccard Score (Class 0): {jaccard_0:.4f}")

cm = confusion_matrix(y_test, y_pred, labels=[1, 0])
np.printoptions(precision=2)

plot_confusion_matrix(cm, ['Heart Disease', 'Not Heart Disease'])
print(classification_report(y_test, y_pred))

print("beta = 0.5: ", fbeta_score(y_test, y_pred, beta=0.5))
print("beta = 2: ", fbeta_score(y_test, y_pred, beta=2))
print("log_loss: ", log_loss(y_test, y_pred))
