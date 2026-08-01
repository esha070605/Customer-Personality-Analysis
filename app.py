import streamlit as st
import pandas as pd
import numpy as np

from customer_personality_analysis import (
    load_dataset,
    clean_data,
    feature_engineering,
    encode_data,
    prepare_data,
    train_model,
    evaluate_model
)

from sklearn.model_selection import train_test_split

st.set_page_config(
    page_title="Customer Personality Analysis",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Customer Personality Analysis")

st.write("Machine Learning using Random Forest")

# Load Dataset

df = load_dataset("dataset/marketing_campaign.csv")

# Sidebar

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Choose a Page",
    [
        "Dataset",
        "Model Performance",
        "Prediction"
    ]
)

# Dataset Page

if page == "Dataset":

    st.header("Dataset")

    st.write(df.head())

    st.write("Shape")

    st.write(df.shape)

    st.write("Missing Values")

    st.write(df.isnull().sum())


# Train Model

df = clean_data(df)

df = feature_engineering(df)

df = encode_data(df)

X, y = prepare_data(df)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

model = train_model(X_train, y_train)

metrics = evaluate_model(
    model,
    X_test,
    y_test
)

# Performance Page

if page == "Model Performance":

    st.header("Random Forest Performance")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Accuracy",
            f"{metrics['accuracy']*100:.2f}%"
        )

        st.metric(
            "Precision",
            f"{metrics['precision']*100:.2f}%"
        )

    with col2:

        st.metric(
            "Recall",
            f"{metrics['recall']*100:.2f}%"
        )

        st.metric(
            "F1 Score",
            f"{metrics['f1']*100:.2f}%"
        )

    st.subheader("Confusion Matrix")

    st.write(metrics["cm"])

    st.subheader("Classification Report")

    st.text(metrics["report"])


# Prediction Page

if page == "Prediction":

    st.header("Customer Prediction")

    income = st.number_input("Income", value=50000)

    education = st.selectbox(
        "Education",
        [
            0,
            1,
            2,
            3,
            4
        ]
    )

    marital = st.selectbox(
        "Marital Status",
        [
            0,
            1,
            2,
            3,
            4
        ]
    )

    kidhome = st.number_input("Kids", 0, 5)

    teenhome = st.number_input("Teenagers", 0, 5)

    recency = st.slider(
        "Recency",
        0,
        100
    )

    purchases = st.number_input(
        "Total Purchases",
        value=10
    )

    if st.button("Predict"):

        prediction = model.predict(
            [[
                income,
                education,
                marital,
                kidhome,
                teenhome,
                recency,
                purchases
            ]]
        )

        if prediction[0] == 1:
            st.success("High Spender")
        else:
            st.warning("Low Spender")