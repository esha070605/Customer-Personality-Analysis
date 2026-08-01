"""
Customer Personality Analysis
Author: Esha Satvase
Environment: Python 3.x (VS Code)

Project:
Customer Personality Analysis using Machine Learning

Dataset:
marketing_campaign.csv
"""

# ==========================
# Import Libraries
# ==========================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ==========================
# Module 1
# Load Dataset
# ==========================

def load_dataset(path):
    """
    Loads dataset from CSV file.
    """
    df = pd.read_csv(path, sep='\t')
    return df


# ==========================
# Module 2
# Data Cleaning
# ==========================

def clean_data(df):

    df = df.copy()

    # Remove missing values
    df.dropna(inplace=True)

    # Remove duplicates
    df.drop_duplicates(inplace=True)

    return df


# ==========================
# Module 3
# Feature Engineering
# ==========================

def feature_engineering(df):

    df = df.copy()

    # Total Amount Spent
    df["Total_Spending"] = (
        df["MntWines"] +
        df["MntFruits"] +
        df["MntMeatProducts"] +
        df["MntFishProducts"] +
        df["MntSweetProducts"] +
        df["MntGoldProds"]
    )

    # Total Purchases
    df["Total_Purchases"] = (
        df["NumDealsPurchases"] +
        df["NumWebPurchases"] +
        df["NumCatalogPurchases"] +
        df["NumStorePurchases"]
    )

    return df


# ==========================
# Module 4
# Encode Categorical Data
# ==========================

def encode_data(df):

    df = df.copy()

    encoder = LabelEncoder()

    categorical_columns = [
        "Education",
        "Marital_Status"
    ]

    for col in categorical_columns:
        df[col] = encoder.fit_transform(df[col])

    return df


# ==========================
# Module 5
# Prepare Data
# ==========================

def prepare_data(df):

    # High spender prediction

    df["High_Spender"] = np.where(
        df["Total_Spending"] >
        df["Total_Spending"].median(),
        1,
        0
    )

    features = [
        "Income",
        "Education",
        "Marital_Status",
        "Kidhome",
        "Teenhome",
        "Recency",
        "Total_Purchases"
    ]

    X = df[features]

    y = df["High_Spender"]

    return X, y


# ==========================
# Module 6
# Train Model
# ==========================

def train_model(X_train, y_train):

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    return model


# ==========================
# Module 7
# Evaluate Model
# ==========================

def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(y_test, predictions)

    recall = recall_score(y_test, predictions)

    f1 = f1_score(y_test, predictions)

    cm = confusion_matrix(y_test, predictions)

    report = classification_report(y_test, predictions)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "cm": cm,
        "report": report
    }


# ==========================
# Main Function
# ==========================

def main():

    dataset = load_dataset("dataset/marketing_campaign.csv")

    dataset = clean_data(dataset)

    dataset = feature_engineering(dataset)

    dataset = encode_data(dataset)

    X, y = prepare_data(dataset)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    model = train_model(X_train, y_train)

    metrics = evaluate_model(model, X_test, y_test)

    return model, metrics


if __name__ == "__main__":

    model, metrics = main()

    print("\n========== MODEL PERFORMANCE ==========\n")

    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall   : {metrics['recall']:.4f}")
    print(f"F1 Score : {metrics['f1']:.4f}")

    print("\nConfusion Matrix\n")
    print(metrics["cm"])

    print("\nClassification Report\n")
    print(metrics["report"])