# Customer Churn Prediction

A supervised binary classification project that predicts customer churn and churn probability from tenure, monthly charges, support calls, and contract length, comparing three scikit-learn classifiers.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UDAYNANNAKA/Customer-churn/blob/main/Untitled13.ipynb)

## Workflow & Key Features

- **Dataset**: In-memory dataset of 40 customer records with four features (`tenure_months`, `monthly_charges`, `support_calls`, `contract_months`) and a binary target (`churn`: `0` = Stayed, `1` = Churned).
- **Exploratory Data Analysis**: Class distribution bar chart and a scatter plot of Tenure vs. Monthly Charges by churn status.
- **Train/Test Split**: Stratified 75/25 split (`train_test_split` with `test_size=0.25`, `stratify=y`, `random_state=42`) yielding 30 training samples and 10 test samples.
- **Models Compared**:
  - **Logistic Regression** (`Pipeline` with `StandardScaler` + `LogisticRegression(max_iter=1000, random_state=42)`) — Accuracy: `1.0`, Precision: `1.0`, Recall: `1.0`, F1: `1.0`
  - **Decision Tree** (`DecisionTreeClassifier(max_depth=3, random_state=42)`) — Accuracy: `0.9`, Precision: `1.0`, Recall: `0.667`, F1: `0.8`
  - **Random Forest** (`RandomForestClassifier(n_estimators=100, max_depth=4, random_state=42)`) — Accuracy: `0.9`, Precision: `1.0`, Recall: `0.667`, F1: `0.8`
- **Evaluation & Visualization**: Classification report, confusion matrix heatmap for Logistic Regression, and a grouped bar chart comparing all three models across Accuracy, Precision, Recall, and F1.
- **Inference**: Sample predictions with `predict` and `predict_proba` for new customer profiles.

## Tech Stack

- Python 3
- `numpy`
- `pandas`
- `matplotlib`
- `scikit-learn` (`train_test_split`, `StandardScaler`, `Pipeline`, `LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`, `accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `confusion_matrix`, `classification_report`)

## Getting Started

1. Clone the repository:
   ```bash
   git clone https://github.com/UDAYNANNAKA/Customer-churn.git
   cd Customer-churn
   ```
2. Install the required packages:
   ```bash
   pip install numpy pandas matplotlib scikit-learn jupyter
   ```
3. Open and run `Untitled13.ipynb` in Jupyter Notebook, JupyterLab, or Google Colab.

## Project Structure

```text
Customer-churn/
├── README.md
└── Untitled13.ipynb
```
