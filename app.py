
import streamlit as st
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

# Page configuration
st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="🏦",
    layout="centered"
)

# Application title
st.title("🏦 Loan Approval Prediction System")
st.write("Predict whether a loan will be approved using Random Forest Classification.")

st.divider()

# Create dataset
data = {
    "income": [5, 6, 7, 8, 3, 4, 5, 3, 7, 8],
    "creditscore": [720, 650, 710, 640, 780, 690, 701, 720, 689, 697],
    "loanamount": [10, 8, 15, 12, 6, 4, 11, 15, 8, 10],
    "employeement": [
        "sal", "self", "emplyed", "sal", "self",
        "emplyed", "sal", "self", "emplyed", "sal"
    ],
    "loanstatus": [
        "yes", "no", "yes", "no", "yes",
        "no", "yes", "no", "yes", "no"
    ]
}

df = pd.DataFrame(data)

# Encode categorical columns
le = LabelEncoder()
le_target = LabelEncoder()

df["employeement"] = le.fit_transform(df["employeement"])
df["loanstatus"] = le_target.fit_transform(df["loanstatus"])

# Features and target
X = df[["income", "creditscore", "loanamount", "employeement"]]
y = df["loanstatus"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.4,
    random_state=42,
    stratify=y
)

# Train evaluation model
evaluation_model = RandomForestClassifier(
    n_estimators=100,
    criterion="gini",
    random_state=42
)

evaluation_model.fit(X_train, y_train)

# Evaluate model
y_pred = evaluation_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

# Train final model using complete dataset
model = RandomForestClassifier(
    n_estimators=100,
    criterion="gini",
    random_state=42
)

model.fit(X, y)

# Input section
st.subheader("Enter Applicant Details")

with st.form("loan_form"):

    income = st.number_input(
        "Income (in dataset units)",
        min_value=0.0,
        value=5.0,
        step=1.0
    )

    creditscore = st.number_input(
        "Credit Score",
        min_value=300,
        max_value=900,
        value=720
    )

    loanamount = st.number_input(
        "Loan Amount (in dataset units)",
        min_value=0.0,
        value=10.0,
        step=1.0
    )

    employeement = st.selectbox(
        "Employment Type",
        ["sal", "self", "emplyed"]
    )

    submit = st.form_submit_button("Predict Loan Status")

# Prediction
if submit:

    employment_encoded = le.transform([employeement])[0]

    input_data = pd.DataFrame(
        [[income, creditscore, loanamount, employment_encoded]],
        columns=["income", "creditscore", "loanamount", "employeement"]
    )

    prediction = model.predict(input_data)[0]

    st.divider()
    st.subheader("Prediction Result")

    if le_target.inverse_transform([prediction])[0] == "yes":
        st.success("Loan Approved! ✅")
    else:
        st.error("Loan Not Approved! ❌")

    probabilities = model.predict_proba(input_data)[0]

    st.write("Prediction Probabilities:")

    for index, probability in enumerate(probabilities):
        status = le_target.inverse_transform([index])[0]
        st.write(f"{status.upper()}: {probability * 100:.2f}%")

# Model evaluation
st.divider()
st.subheader("Model Performance")

col1, col2 = st.columns(2)

with col1:
    st.metric("Model Accuracy", f"{accuracy * 100:.2f}%")

with col2:
    st.metric("Number of Trees", "100")

st.write("### Confusion Matrix")

st.dataframe(
    pd.DataFrame(
        cm,
        index=["Actual No", "Actual Yes"],
        columns=["Predicted No", "Predicted Yes"]
    )
)

st.write("### Classification Report")

report = classification_report(
    y_test,
    y_pred,
    target_names=["No", "Yes"],
    output_dict=True,
    zero_division=0
)

st.dataframe(pd.DataFrame(report).transpose())

st.caption("Developed using Python, Scikit-learn and Streamlit.")
