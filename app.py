import streamlit as st

st.set_page_config(page_title="Loan Predictor", layout="wide")

import pickle
import numpy as np
import matplotlib.pyplot as plt

# Load model & scaler
model = pickle.load(open("models.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# UI HEADER 
st.markdown("""
<style>
.stApp {
    background: linear-gradient(to right, #0f2027, #203a43, #2c5364);
    color: white;
}
.card {
    padding: 20px;
    border-radius: 12px;
    background: rgba(255,255,255,0.05);
    text-align: center;
    box-shadow: 0px 4px 10px rgba(0,0,0,0.3);
}
.stButton>button {
    background-color: #2E86C1;
    color: white;
    border-radius: 10px;
    height: 3em;
     width: 100%;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="card">
    <h1>🏦 Loan Approval Prediction System</h1>
    <p style='color:lightgray;'>Smart AI-based loan eligibility analysis</p>
</div>
""", unsafe_allow_html=True)

#  SIDEBAR INPUT 
with st.sidebar:
    st.markdown("### ⚙️ Enter Applicant Details")

    income = st.number_input("Applicant Income")
    loan_amount = st.number_input("Loan Amount")
    credit_score = st.slider("Credit Score", 300, 900, 650)
    education = st.selectbox("Education", ["Graduate", "Not Graduate"])

    predict_btn = st.button("🚀 Predict", use_container_width=True)

# -- EMI CALCULATOR --
st.markdown("### 💳 EMI Calculator")
interest = st.slider("Interest Rate (%)", 5, 20, 10)

if income > 0 and loan_amount > 0:
    r = interest / 100 / 12
    n = 60
    emi_calc = (loan_amount * r * (1 + r)**n) / ((1 + r)**n - 1)
    
    st.markdown(f"""
    <div class="card">
    <h3>💳 EMI Calculator</h3>
    <p>Interest Rate: {interest}%</p>
    <p>Estimated EMI: ₹ {round(emi_calc,2)}</p>
    </div>
    """, unsafe_allow_html=True)

# PREDICTION 
if predict_btn:

    #  VALIDATION 
    if income <= 0:
        st.warning("Please enter valid income")
        st.stop()

    if loan_amount <= 0:
        st.warning("Please enter valid loan amount")
        st.stop()

    #  FEATURE ENGINEERING 
    education_val = 1 if education == "Graduate" else 0

    Loan_Income_Ratio = loan_amount / income if income > 0 else 0


    tenure_months = 60
    r = interest / 100 / 12
    n = tenure_months
    EMI = (loan_amount * r * (1 + r)**n) / ((1 + r)**n - 1)
    
    Affordability = income - EMI
    EMI_Income_Ratio = EMI / income if income > 0 else 0

    
    # Credit Category
    if credit_score >= 750:
        Credit_Category = 2
    elif credit_score >= 650:
        Credit_Category = 1
    else:
        Credit_Category = 0

    # Risk Score
    Risk_Score = (
        (Loan_Income_Ratio * 0.4) +
        (EMI_Income_Ratio * 0.4) +
        ((1 - credit_score / 900) * 0.2)
        )

    # Income Stability
    Income_Stability = 1 if income > 5000 else 0

    # BANK ELIGIBILITY
    max_emi = income * 0.4
    eligible_loan = (max_emi * ((1 + r)**n - 1)) / (r * (1 + r)**n)



    # FINAL INPUT 
    input_data = np.array([[
        income,
        loan_amount,
        credit_score,
        education_val,
        Loan_Income_Ratio,
        Affordability,
        EMI_Income_Ratio,
        Credit_Category,
        Risk_Score,
        Income_Stability
    ]])

    try:
        input_scaled = scaler.transform(input_data)

        prob = model.predict_proba(input_scaled)

        prob_value = prob[0][1]

        # REAL BANK DECISION LOGIC 

        emi_ratio = EMI_Income_Ratio

        if emi_ratio <= 0.4:
            prob_value += 0.15
        elif emi_ratio > 0.6:
            prob_value -= 0.2

        if credit_score > 750:
            prob_value += 0.1
            
        elif credit_score < 600:
            prob_value -= 0.1

        if loan_amount <= eligible_loan:
            prob_value += 0.1
            
        else:
            prob_value -= 0.25

        # clamp
        prob_value = max(0, min(prob_value, 1))

        #  OUTPUT
        st.markdown("---")
        st.subheader("📈 Prediction Result")

        # 🎯 SCORE
        st.markdown("### 🎯 Approval Score")
        st.progress(int(prob_value * 100))
        st.markdown(f"<h3 style='text-align:center;'>{round(prob_value*100,2)}%</h3>", unsafe_allow_html=True)

        # STATUS
        if prob_value > 0.7:
            st.success("Strong Approval")
        elif prob_value > 0.4:
            st.warning("Moderate Risk")
        else:
            st.error("High Risk")

        # SUMMARY 
        st.markdown("### 💼 Financial Summary")
        col1, col2, col3 = st.columns(3)

        col1.metric("EMI (5yr)", f"₹ {round(EMI,2)}")
        col2.metric("EMI Ratio", f"{round(EMI_Income_Ratio*100,2)}%")
        col3.metric("Eligible Loan", f"₹ {round(eligible_loan,2)}")

        st.markdown("### 📊 EMI Health Score")

        emi_percent = min(int(EMI_Income_Ratio * 100), 100)

        if EMI_Income_Ratio <= 0.3:
            st.success("🟢 Healthy EMI Level")
        elif EMI_Income_Ratio <= 0.5:
            st.warning("🟡 Moderate EMI Load")
        else:
            st.error("🔴 High EMI Burden")

        if loan_amount > eligible_loan:
            st.warning("Requested loan exceeds eligibility")

        st.progress(emi_percent)

        st.markdown(f"<h4 style='text-align:center'>{emi_percent}% of income used for EMI</h4>", unsafe_allow_html=True)


        st.markdown("### ⚙️ Derived Features (Auto Calculated)")

        st.write(f"""
        - Loan Income Ratio: {round(Loan_Income_Ratio,2)}
        - EMI Income Ratio: {round(EMI_Income_Ratio,2)}
        - Risk Score: {round(Risk_Score,2)}
        - Credit Category: {Credit_Category}
        - Income Stability: {Income_Stability}
        """)

        # VISUAL 
        st.markdown("---")
        st.subheader("📊 Approval Distribution")

        fig, ax = plt.subplots(figsize=(2,2))
        ax.pie(
            [prob_value, 1 - prob_value],
            labels=["Approved", "Rejected"],
            autopct='%1.1f%%'
        )
        st.pyplot(fig)

        #  EXPLANATION =
        st.markdown("### 🧠 Decision Explanation")

        if Loan_Income_Ratio > 0.4:
            st.write("Loan is high compared to income")

        if credit_score < 600:
            st.write("Low credit score")

        if Affordability < 0:
            st.write("Income insufficient for EMI")

        # SMART SUGGESTIONS 
        st.markdown("### 💡 AI Suggestions for Improvement")

        if credit_score < 650:
            st.write("Improve credit score")

        if Loan_Income_Ratio > 0.4:
            st.write("Reduce loan amount")

        if Affordability < 0:
            st.write("Increase income or reduce EMI")

        # Final Decision
        st.markdown("---")

        if prob_value > 0.5:
            st.success("Loan Approved 🎉")
        else:
            st.error("Loan Rejected")
            st.info(f"💡 Max Eligible Loan: ₹ {round(eligible_loan, 2)}")

    except Exception as e:
        st.error(f"Error: {e}")

#  FOOTER 
st.markdown("---")

st.markdown("""
<div style='
    text-align: center;
    padding: 20px;
    border-radius: 12px;
    background: rgba(255,255,255,0.05);
    box-shadow: 0px 4px 10px rgba(0,0,0,0.3);
    margin-top: 20px;
'>
    <h3>👨‍💻 Developed by</h3>
    <p style='font-size:18px; font-weight:bold;'>
        Shivam Kumar • Mahender Kumar
    </p>
    <p style='color:lightgray; font-size:14px;'>
        🎓 Final Year Machine Learning Project | AI & Data Science
    </p>
</div>
""", unsafe_allow_html=True)