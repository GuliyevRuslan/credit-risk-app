import streamlit as st
import pandas as pd
import pickle

# Load all 3 trained models
with open('all_models.pkl', 'rb') as f:
    models = pickle.load(f)

# Load the comparison results table
comparison_df = pd.read_csv('comparison_results.csv')

st.title("Credit Risk Model — Comparison & Live Prediction")

# ------------------------
# SECTION 1: Model Comparison
# ------------------------
st.header("Model Comparison")
st.write("Performance of Logistic Regression, Random Forest, and XGBoost on the test set:")
st.dataframe(comparison_df)

st.bar_chart(comparison_df.set_index('Model')[['ROC AUC', 'Gini', 'F1']])

# ------------------------
# SECTION 2: Live Prediction
# ------------------------
st.header("Live Prediction")
st.write("Enter applicant details and choose a model to predict default risk.")

model_choice = st.selectbox("Choose a model", ['Random Forest', 'XGBoost'])

num_credit_card = st.number_input("Number of Credit Cards", min_value=0, max_value=20, value=2)
interest_rate = st.number_input("Interest Rate (%)", min_value=0, max_value=50, value=10)
delay_from_due_date = st.number_input("Delay from Due Date (days)", min_value=0, max_value=100, value=5)
num_credit_inquiries = st.number_input("Number of Credit Inquiries", min_value=0, max_value=20, value=2)
outstanding_debt = st.number_input("Outstanding Debt", min_value=0.0, value=500.0)

occupation = st.selectbox("Occupation", ['Accountant','Architect','Developer','Doctor','Engineer',
    'Entrepreneur','Journalist','Lawyer','Manager','Mechanic','MediaManager','Musician',
    'Scientist','Teacher','Writer'])
month = st.selectbox("Month", ['January','February','March','April','May','June','July','August'])
payment_min_amount = st.selectbox("Payment of Min Amount", ['Yes','No','NM'])
payment_behaviour = st.selectbox("Payment Behaviour", ['HighspentLargevaluepayments',
    'HighspentMediumvaluepayments','HighspentSmallvaluepayments','LowspentLargevaluepayments',
    'LowspentMediumvaluepayments','LowspentSmallvaluepayments','other'])

if st.button("Predict Risk"):
    model = models[model_choice]

    input_df = pd.DataFrame([{
        'NumCreditCard': num_credit_card,
        'InterestRate': interest_rate,
        'Delayfromduedate': delay_from_due_date,
        'NumCreditInquiries': num_credit_inquiries,
        'OutstandingDebt': outstanding_debt,
        'Occupation': occupation,
        'Month': month,
        'PaymentofMinAmount': payment_min_amount,
        'PaymentBehaviour': payment_behaviour
    }])

    input_encoded = pd.get_dummies(input_df, columns=['Occupation','Month','PaymentofMinAmount','PaymentBehaviour'])
    input_encoded = input_encoded.reindex(columns=model.feature_names_in_, fill_value=0)

    prob = model.predict_proba(input_encoded)[:, 1][0]

    st.subheader(f"Predicted Probability of Default ({model_choice}): {prob:.2%}")

    if prob < 0.10:
        st.success("Low Risk")
    elif prob < 0.20:
        st.warning("Medium Risk")
    else:
        st.error("High Risk")