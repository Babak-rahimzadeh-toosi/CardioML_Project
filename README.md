# Heart Disease Classification Using Four Machine Learning Algorithms

## Description

This project explores the application of machine learning classification algorithms to the Heart Disease dataset. It involves data preprocessing, model training, prediction, and performance evaluation using four different classification methods.

## Features
- **Data Analysis** : Exploring and analyzing heart disease data to identify patterns and relationships between clinical features and heart disease.
- **Data Preprocessing** :  Cleaning the dataset, handling missing values, and preparing data for machine learning.
- **Feature Scaling** : Applying StandardScaler to standardize numerical features and improve model performance.
- **Data Splitting** : Dividing the dataset into training and testing sets to evaluate model generalization.
- **Logistic Regression** : Implementing logistic regression for binary heart disease classification.
- **Support Vector Machine (SVM)** : Applying SVM to classify patients based on their clinical characteristics.
- **K-Nearest Neighbors (KNN)** : Using KNN to predict heart disease based on similarities between patient records.
- **Decision Tree** : Implementing decision tree classification using entropy and controlling tree depth.
- **Model Comparison** : Comparing the performance of four classification algorithms.
- **Model Evaluation** : Evaluating model performance using Accuracy and Confusion Matrix.
- **Data Visualization** : Visualizing model results, confusion matrices, and decision tree structures.

## Technologies

- **Python** : Main programming language.
- **NumPy** : Numerical computations and array operations.
- **Pandas** : Data loading, cleaning, preprocessing, and manipulation.
- **Matplotlib** : Data visualization and plotting model results.
- **Scikit-learn** : Implementing classification algorithms (Logistic Regression, SVM, KNN, and Decision Tree), data preprocessing, feature scaling, and model evaluation.
- **Graphviz** : Visualizing and exporting the decision tree structure.

## Project Structure 

```test
CardioML_Project/
├── data/
│   └── heart.csv
├── Heart_Disease.png
├── main.py
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

## Installation 

### 1. Clone the repository

```bash
git clone <repository-url>
cd <repository-directory>
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the virtual environment

On Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the project

```bash
python classification.py
```

## Machine Learning

This project implements four machine learning classification algorithms to predict the presence of heart disease based on clinical and medical data. The models use different classification techniques to identify patterns in patient records and compare their predictive performance.

### Implemented Models

1. **Logistic Regression:** Uses a logistic function to estimate the probability of heart disease.
2. **Support Vector Machine (SVM):** Uses an optimal decision boundary to distinguish between patients with and without heart disease.
3. **K-Nearest Neighbors (KNN):** Classifies patients based on the similarity of their clinical features to neighboring data points.
4. **Decision Tree:** Uses a tree-based structure with entropy as the splitting criterion to classify patients.

### Model Evaluation

The classification models are evaluated using various performance metrics to measure their predictive accuracy and classification quality.

The following evaluation metrics are used:

- **Accuracy Score** : Measures the overall proportion of correctly classified instances.
- **Precision** : Measures the proportion of correctly predicted positive cases among all predicted positive cases.
- **Recall** : Measures the proportion of actual positive cases correctly identified by the model.
- **F1-Score** : Calculates the harmonic mean of precision and recall.
- **Jaccard Score** : Measures the similarity between predicted and actual class labels.
- **Log Loss** : Evaluates the accuracy of predicted class probabilities.
- **F-Beta Score** : Evaluates the balance between precision and recall by assigning different weights to each.
- **Confusion Matrix** : Visualizes the classification results for two selected models.

Accuracy is calculated for all four classification models, while the other evaluation metrics are applied to two selected models: Logistic Regression and Support Vector Machine (SVM).

### Model Results

The following table compares the accuracy of the four implemented classification algorithms.

| Model                        | Accuracy |
| ---------------------------- | -------- |
| Logistic Regression          | 0.7900   |
| Support Vector Machine (SVM) | 0.7400   |
| K-Nearest Neighbors (KNN)    | 0.8033   |
| Decision Tree                | 0.6721   |


## License

This project is available under the MIT License.