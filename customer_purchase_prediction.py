"""Customer Purchase Prediction Using Machine Learning.

Run with: streamlit run customer_purchase_prediction.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


st.set_page_config(
    page_title="Customer Purchase Prediction",
    page_icon="🛍️",
    layout="wide",
)

NUMERIC_FEATURES = [
    "Customer Age",
    "Annual Income",
    "Browsing Time",
    "Number of Products Viewed",
    "Previous Purchases",
    "Time Spent on Website",
    "Discount Offered",
]
CATEGORICAL_FEATURES = ["Gender", "Purchase History"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "Customer Purchase"


@st.cache_data
def generate_dataset(number_of_records=1500):
    """Create reproducible synthetic customer data with behavior-based outcomes."""
    rng = np.random.default_rng(42)
    age = rng.integers(18, 71, number_of_records)
    gender = rng.choice(["Female", "Male", "Other"], number_of_records, p=[0.49, 0.49, 0.02])
    income = np.clip(rng.normal(65000, 22000, number_of_records), 18000, 160000).round(0)
    browsing_time = np.clip(rng.gamma(2.4, 4.0, number_of_records), 1, 35).round(1)
    products_viewed = np.clip(rng.poisson(5, number_of_records) + 1, 1, 25)
    previous_purchases = np.clip(rng.poisson(2.2, number_of_records), 0, 15)
    website_time = np.clip(
        browsing_time * rng.uniform(1.0, 2.8, number_of_records)
        + rng.normal(3, 5, number_of_records),
        1,
        90,
    ).round(1)
    discount = rng.integers(0, 41, number_of_records)

    purchase_history = np.select(
        [previous_purchases == 0, previous_purchases >= 5],
        ["Never", "Frequent"],
        default="Occasional",
    )

    # Generate outcomes using only information available before the purchase.
    purchase_score = (
        -2.3
        + 0.045 * browsing_time
        + 0.11 * products_viewed
        + 0.12 * previous_purchases
        + 0.025 * website_time
        + 0.025 * discount
        + 0.000008 * (income - 60000)
        - 0.012 * np.abs(age - 38)
    )
    purchase_probability = 1 / (1 + np.exp(-purchase_score))
    purchased = rng.binomial(1, purchase_probability)

    return pd.DataFrame(
        {
            "Customer Age": age,
            "Gender": gender,
            "Annual Income": income.astype(int),
            "Browsing Time": browsing_time,
            "Number of Products Viewed": products_viewed,
            "Previous Purchases": previous_purchases,
            "Time Spent on Website": website_time,
            "Discount Offered": discount,
            "Purchase History": purchase_history,
            TARGET: purchased,
        }
    )


@st.cache_resource
def train_model():
    """Split the data and train a preprocessing and Random Forest pipeline."""
    data = generate_dataset()
    x = data[FEATURES]
    y = data[TARGET]
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=120,
                    random_state=42,
                    class_weight="balanced",
                    n_jobs=-1,
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    metrics = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1-score": f1_score(y_test, predictions, zero_division=0),
        "Confusion Matrix": confusion_matrix(y_test, predictions),
    }
    return data, model, metrics


def show_metric(label, value):
    """Display a classification metric as a percentage."""
    st.metric(label, f"{value:.1%}")


def show_analytics(data, model, metrics):
    st.header("Dashboard Analytics")
    purchase_rate = data[TARGET].mean()
    non_purchase_rate = 1 - purchase_rate

    metric_columns = st.columns(6)
    metric_columns[0].metric("Total customers", f"{len(data):,}")
    metric_columns[1].metric("Purchase rate", f"{purchase_rate:.1%}")
    metric_columns[2].metric("Non-purchase rate", f"{non_purchase_rate:.1%}")
    for column, metric_name in zip(metric_columns[3:], ["Accuracy", "Precision", "Recall"]):
        column.metric(metric_name, f"{metrics[metric_name]:.1%}")

    chart_columns = st.columns(2)
    with chart_columns[0]:
        st.subheader("Purchase vs Non-Purchase")
        counts = data[TARGET].value_counts().reindex([1, 0], fill_value=0)
        figure, axis = plt.subplots(figsize=(6, 3.5))
        axis.bar(["Purchase", "Non-Purchase"], counts.values, color=["#2e9d62", "#dd5b5b"])
        axis.set_ylabel("Customers")
        axis.set_ylim(0, max(counts.max() * 1.15, 1))
        st.pyplot(figure)
        plt.close(figure)

    with chart_columns[1]:
        st.subheader("Customer Age Distribution")
        figure, axis = plt.subplots(figsize=(6, 3.5))
        axis.hist(data["Customer Age"], bins=18, color="#4c78a8", edgecolor="white")
        axis.set_xlabel("Age")
        axis.set_ylabel("Customers")
        st.pyplot(figure)
        plt.close(figure)

    chart_columns = st.columns(2)
    with chart_columns[0]:
        st.subheader("Annual Income Distribution")
        figure, axis = plt.subplots(figsize=(6, 3.5))
        axis.hist(data["Annual Income"], bins=20, color="#f2a541", edgecolor="white")
        axis.set_xlabel("Annual income")
        axis.set_ylabel("Customers")
        st.pyplot(figure)
        plt.close(figure)

    with chart_columns[1]:
        st.subheader("Feature Importance")
        fitted_preprocessor = model.named_steps["preprocessor"]
        feature_names = fitted_preprocessor.get_feature_names_out()
        importances = model.named_steps["classifier"].feature_importances_
        top_indexes = np.argsort(importances)[-10:]
        figure, axis = plt.subplots(figsize=(7, 4))
        axis.barh(
            [feature_names[index].replace("numeric__", "").replace("categorical__", "") for index in top_indexes],
            importances[top_indexes],
            color="#4c78a8",
        )
        axis.set_xlabel("Importance")
        figure.tight_layout()
        st.pyplot(figure)
        plt.close(figure)


def show_model_performance(metrics):
    st.header("Model Performance")
    columns = st.columns(4)
    for column, name in zip(columns, ["Accuracy", "Precision", "Recall", "F1-score"]):
        with column:
            show_metric(name, metrics[name])

    matrix = metrics["Confusion Matrix"]
    st.subheader("Confusion Matrix")
    matrix_frame = pd.DataFrame(
        matrix,
        index=["Actual: Unlikely", "Actual: Likely"],
        columns=["Predicted: Unlikely", "Predicted: Likely"],
    )
    st.dataframe(matrix_frame, use_container_width=True)
    st.caption("Rows are actual classes; columns are model predictions.")


def show_prediction(model):
    st.header("Customer Input")
    with st.form("customer_input_form"):
        columns = st.columns(2)
        age = columns[0].slider("Age", min_value=18, max_value=90, value=35)
        gender = columns[1].selectbox("Gender", ["Female", "Male", "Other"])
        income = columns[0].number_input(
            "Annual Income", min_value=0, max_value=1_000_000, value=60000, step=1000
        )
        browsing = columns[1].slider("Browsing Time (minutes)", 1.0, 35.0, 12.0, 0.5)
        viewed = columns[0].number_input(
            "Number of Products Viewed", min_value=0, max_value=100, value=5, step=1
        )
        previous = columns[1].number_input(
            "Previous Purchases", min_value=0, max_value=100, value=2, step=1
        )
        time_on_site = columns[0].slider(
            "Time Spent on Website (minutes)", 1.0, 90.0, 25.0, 1.0
        )
        discount = columns[1].slider("Discount Offered (%)", 0, 50, 10)
        history_options = ["Never", "Occasional", "Frequent"]
        suggested_history = (
            "Never" if previous == 0 else "Frequent" if previous >= 5 else "Occasional"
        )
        history = columns[0].selectbox(
            "Purchase History",
            history_options,
            index=history_options.index(suggested_history),
            help="A summary of purchases made before this visit.",
        )
        submitted = st.form_submit_button("Predict Customer Purchase", type="primary")

    if submitted:
        customer = pd.DataFrame(
            [
                {
                    "Customer Age": age,
                    "Gender": gender,
                    "Annual Income": income,
                    "Browsing Time": browsing,
                    "Number of Products Viewed": viewed,
                    "Previous Purchases": previous,
                    "Time Spent on Website": time_on_site,
                    "Discount Offered": discount,
                    "Purchase History": history,
                }
            ],
            columns=FEATURES,
        )
        probabilities = model.predict_proba(customer)[0]
        purchase_probability = float(probabilities[1])
        purchase_prediction = int(model.predict(customer)[0])

        st.subheader("Prediction Result")
        if purchase_prediction == 1:
            st.success("🟢 Likely to Purchase")
            explanation = "The model estimates that this customer is more likely to purchase."
        else:
            st.error("🔴 Unlikely to Purchase")
            explanation = "The model estimates that this customer is less likely to purchase."
        st.write(explanation)
        st.metric("Estimated purchase probability", f"{purchase_probability:.1%}")
        st.caption(
            "This is the model's estimated probability, not a guarantee or a measure of certainty."
        )
        probability_figure, probability_axis = plt.subplots(figsize=(7, 1.5))
        probability_axis.barh(
            ["Estimated probability"],
            [purchase_probability],
            color="#2e9d62" if purchase_prediction == 1 else "#dd5b5b",
        )
        probability_axis.set_xlim(0, 1)
        probability_axis.set_xlabel("Probability")
        probability_axis.xaxis.set_major_formatter(
            plt.FuncFormatter(lambda value, _: f"{value:.0%}")
        )
        probability_figure.tight_layout()
        st.pyplot(probability_figure)
        plt.close(probability_figure)


def show_explanation():
    st.header("About the Project")
    with st.expander("Simple machine learning explanation", expanded=True):
        st.markdown(
            """
            - **What is customer purchase prediction?** It estimates whether a customer is likely to buy.
            - **Why use machine learning?** It can learn useful patterns from many examples of customer activity.
            - **How does Random Forest work?** It combines the decisions of many decision trees to make a prediction.
            - **Input features:** Age, gender, income, browsing time, products viewed, previous purchases,
              time on the website, discount, and purchase history.
            - **Output:** Likely to Purchase or Unlikely to Purchase, with an estimated purchase probability.
            - **Benefits:** The project demonstrates customer analytics, classification, preprocessing, and model evaluation.

            The dashboard uses a reproducible synthetic dataset for demonstration. Its predictions should not be
            treated as real-world business advice.
            """
        )


def main():
    st.title("Customer Purchase Prediction Using Machine Learning")
    st.write("Predict customer purchasing behavior using machine learning.")

    try:
        data, model, metrics = train_model()
    except (ValueError, KeyError) as error:
        st.error(f"The dataset or model could not be prepared: {error}")
        st.stop()

    show_prediction(model)
    st.divider()
    show_analytics(data, model, metrics)
    show_model_performance(metrics)
    show_explanation()


if __name__ == "__main__":
    main()
