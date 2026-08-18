import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
# ============================================================
# LOAD MODEL AND DATA
# ============================================================
model = joblib.load("churn_model.pkl")

df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

predictions_df = pd.read_csv("churn_risk_predictions.csv")

# ============================================================
# PAGE CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="Customer Churn Risk Assessment",
    page_icon="📊",
    layout="wide"
)

# CUSTOM CSS
st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        135deg,
        #0f172a,
        #1e293b,
        #0f172a
    );
}

h1, h2, h3, h4 {
    color: white !important;
}

.stApp p,
.stApp label {
    color: #f8fafc;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

[data-testid="stMetric"] {
    background-color: rgba(255,255,255,0.08);
    padding: 15px;
    border-radius: 12px;
}

.stButton > button {
    background-color: #2563eb;
    color: white !important;
    border-radius: 8px;
    font-weight: bold;
}

.stButton > button:hover {
    background-color: #1d4ed8;
}

</style>
""", unsafe_allow_html=True)
# ============================================================
# SIDEBAR NAVIGATION
# ============================================================
with st.sidebar:

    st.title("📊 ChurnGuard AI")
    st.image(
            "assets/logo.png",
            width=180
        )
    st.markdown("---")

st.sidebar.title("📌 Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "🏠 Home",
        "📊 Dashboard",
        "🔮 Churn Prediction",
        "🤖 Model Performance",
        "📁 Dataset",
        "📝 Conclusion"
    ]
)
# ============================================================
# HOME PAGE
# ============================================================
if page == "🏠 Home":

    st.title("📊 Machine Learning-Based Customer Churn Risk Assessment")

    st.subheader(
        "Customer Churn Risk Assessment and Prediction"
    )

    st.write(
        """
        Customer churn refers to customers leaving a company or
        discontinuing its services. This project uses Machine Learning
        to analyze customer information, predict the probability of
        churn, and classify customers into different risk categories.
        """
    )

    st.divider()

    # PROJECT OBJECTIVE
    st.header("🎯 Project Objective")

    st.write(
        """
        The main objective of this project is to identify customers
        who are likely to churn and help businesses take proactive
        customer-retention actions.
        """
    )

    # APPLICATION FEATURES
    st.header("🔍 What This Application Does")

    col1, col2 = st.columns(2)

    with col1:
        st.write("📊 **Customer Data Analysis**")
        st.write("Analyze customer characteristics and behavior.")

        st.write("🤖 **Machine Learning Prediction**")
        st.write("Predict whether a customer is likely to churn.")

        st.write("📈 **Churn Probability**")
        st.write("Calculate the probability of customer churn.")

    with col2:
        st.write("⚠️ **Risk Classification**")
        st.write(
            "Classify customers as Low Risk, Medium Risk, or High Risk."
        )

        st.write("📊 **Interactive Dashboard**")
        st.write("Explore customer churn patterns and insights.")

        st.write("💡 **Business Insights**")
        st.write(
            "Help identify high-risk customers for retention strategies."
        )

    st.divider()

    # MACHINE LEARNING MODEL
    st.header("🤖 Machine Learning Model")

    st.write(
        """
        Two Machine Learning models were evaluated for customer
        churn prediction:
        """
    )

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Logistic Regression Accuracy",
            "79.39%"
        )

    with col2:
        st.metric(
            "Random Forest Accuracy",
            "78.96%"
        )

    st.success(
        "Logistic Regression was selected as the final model "
        "because it achieved better overall performance."
    )

    st.divider()

    # TECHNOLOGY STACK
    st.header("🛠️ Technology Stack")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Programming")
        st.write("🐍 Python")
        st.write("🐼 Pandas")
        st.write("🔢 NumPy")

    with col2:
        st.subheader("Machine Learning")
        st.write("Scikit-learn")
        st.write("Logistic Regression")
        st.write("Random Forest")

    with col3:
        st.subheader("Visualization")
        st.write("📊 Matplotlib")
        st.write("📈 Seaborn")
        st.write("📊 Power BI")
        st.write("🌐 Streamlit")

    st.divider()

    # PROJECT WORKFLOW
    st.header("📌 Project Workflow")

    st.markdown(
        """
        **Customer Data**
        ↓
        
        **Data Cleaning**
        ↓
        
        **Exploratory Data Analysis**
        ↓
        
        **Feature Engineering**
        ↓
        
        **Data Encoding**
        ↓
        
        **Machine Learning**
        ↓
        
        **Churn Probability Prediction**
        ↓
        
        **Risk Classification**
        ↓
        
        **Streamlit + Power BI Dashboard**
        """
    )

    st.divider()

    # PROJECT OUTCOME
    st.header("💡 Project Outcome")

    st.write(
        """
        The system helps identify customers who have a higher
        probability of leaving the service. Businesses can use
        these predictions to focus their customer-retention
        strategies on high-risk customers.
        """
    )

    st.info(
        "Use the navigation menu on the left to explore the "
        "Dashboard, Churn Prediction, Model Performance, "
        "Dataset, and Conclusion."
    )
# ============================================================
# DASHBOARD
# ============================================================
elif page == "📊 Dashboard":
    st.image(
        "assets/banner.png",
        width="stretch"
    )

    st.title("📊 Customer Churn Dashboard")

    total_customers = len(df)

    churned_customers = (df["Churn"] == "Yes").sum()

    churn_rate = (
        churned_customers / total_customers
    ) * 100

    # KPI CARDS
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Customers",
        total_customers
    )

    col2.metric(
        "Churned Customers",
        churned_customers
    )

    col3.metric(
        "Churn Rate",
        f"{churn_rate:.2f}%"
    )

    if "RiskCategory" in predictions_df.columns:

        high_risk = (
            predictions_df["RiskCategory"] == "High Risk"
        ).sum()

    else:
        high_risk = 0

    col4.metric(
        "High Risk Customers",
        high_risk
    )

    st.divider()

    # CHURN DISTRIBUTION
    st.subheader("📈 Churn Distribution")

    churn_counts = df["Churn"].value_counts()

    st.bar_chart(churn_counts)

    # CONTRACT ANALYSIS
    if "Contract" in df.columns:

        st.subheader("📊 Churn by Contract")

        contract_churn = pd.crosstab(
            df["Contract"],
            df["Churn"]
        )

        st.bar_chart(contract_churn)

    # MONTHLY CHARGES
    if "MonthlyCharges" in df.columns:

        st.subheader("💰 Monthly Charges")

        st.bar_chart(
            df["MonthlyCharges"].head(50)
        )
        st.success(
    """
    **📌 Key Insights**

    • Total customers and churn rate are monitored in real time.  
    • High-risk customers are identified using Logistic Regression.  
    • Contract type and monthly charges are major factors influencing churn.
    """
)
# ============================================================
# CHURN PREDICTION
# ============================================================
elif page == "🔮 Churn Prediction":

    st.header("🔮 Customer Churn Prediction")
    st.info(
        "Enter the important customer details below to estimate "
        "the customer's churn probability and risk level."
    )

    st.header("👤 Customer Information")
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior_citizen = st.selectbox("Senior Citizen", [0, 1])
    Partner= st.selectbox("Partner", ["No", "Yes"])
    tenure = st.number_input("Tenure (Months)", 0, 130, 12)
    monthly_charges = st.number_input("Monthly Charges", 00, 1000, 50)
    contract = st.selectbox(
    "Contract",
    ["Month-to-month", "One year", "Two year"]
    ) 
    if st.button("🔮 Predict"):

        total_charges = monthly_charges * tenure

        input_data = {
            "gender_Male": int(gender == "Male"),
            "SeniorCitizen": senior_citizen,
            "Partner_Yes": int(Partner == "Yes"),
            "tenure": tenure,
            "MonthlyCharges": monthly_charges,
            "Contract_One year": int(contract == "One year"),
            "Contract_Two year": int(contract == "Two year"),
        }
        input_df = pd.DataFrame([input_data])

        input_df = input_df.reindex(
        columns=model.feature_names_in_,
        fill_value=0
        )

        # --------------------------------------------
        # Prediction
        # --------------------------------------------

        prediction = model.predict(input_df)[0]

        probability = model.predict_proba(
            input_df
        )[0][1]

        probability_percentage = probability * 100

        # Risk category
        if probability_percentage < 30:
            risk = "Low Risk"
        elif probability_percentage < 60:
            risk = "Medium Risk"
        else:
            risk = "High Risk"

        # --------------------------------------------
        # Display Result
        # --------------------------------------------

        st.subheader("📊 Prediction Result")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Churn Probability",
            f"{probability_percentage:.2f}%"
        )

        if prediction == 1:
            prediction_text = "Likely to Churn"
        else:
            prediction_text = "Likely to Stay"

        col2.metric(
            "Prediction",
            prediction_text
        )

        col3.metric(
            "Risk Category",
            risk
        )

        st.progress(
            float(probability)
        )

        if risk == "High Risk":

            st.error(
                "⚠️ High Risk: Immediate customer retention "
                "action may be required."
            )

        elif risk == "Medium Risk":

            st.warning(
                "⚠️ Medium Risk: This customer should be monitored."
            )

        else:

            st.success(
                "✅ Low Risk: This customer has a relatively "
                "low probability of churn."
            )
# ============================================================
# MODEL PERFORMANCE
# ============================================================
elif page == "🤖 Model Performance":

    st.title("🤖 Model Performance")

    st.write(
        "Performance of the Machine Learning models used "
        "for customer churn prediction."
    )

    st.divider()

    # Your actual results
    performance = pd.DataFrame({

        "Model": [
            "Logistic Regression",
            "Random Forest"
        ],

        "Accuracy": [
            0.793888,
            0.789623
        ],

        "Precision": [
            0.636364,
            0.630000
        ],

        "Recall": [
            0.524064,
            0.505348
        ],

        "F1-Score": [
            0.574780,
            0.560831
        ]
    })

    st.dataframe(
        performance,
        width="stretch"
    )

    st.subheader("📈 Model Comparison")

    chart_data = performance.set_index(
        "Model"
    )

    st.bar_chart(
        chart_data
    )

    st.success(
        "Logistic Regression achieved the best overall "
        "performance among the two tested models."
    )
# ============================================================
# DATASET
# ============================================================
elif page == "📁 Dataset":

    st.title("📁 Customer Churn Dataset")

    col1, col2 = st.columns(2)

    col1.metric(
        "Rows",
        df.shape[0]
    )

    col2.metric(
        "Columns",
        df.shape[1]
    )

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(20),
        width="stretch"
    )

    st.subheader("Dataset Information")

    st.write(
        "Number of rows:",
        df.shape[0]
    )

    st.write(
        "Number of columns:",
        df.shape[1]
    )

    # Download
    csv = df.to_csv(
        index=False
    )

    st.download_button(
        "⬇️ Download Dataset",
        csv,
        "customer_churn_dataset.csv",
        "text/csv"
    )
# ============================================================
# CONCLUSION
# ============================================================
elif page == "📝 Conclusion":

    st.title("📝 Project Conclusion")

    st.write(
        "The Machine Learning-Based Customer Churn Risk "
        "Assessment system predicts the probability of "
        "customer churn and identifies customers according "
        "to their risk level."
    )

    st.header("🎯 Key Results")

    st.write(
        "• Logistic Regression achieved approximately "
        "79.39% accuracy."
    )

    st.write(
        "• Random Forest achieved approximately "
        "78.96% accuracy."
    )

    st.write(
        "• Logistic Regression was selected as the final "
        "model based on the evaluation results."
    )

    st.write(
        "• The system provides churn probability and "
        "risk classification."
    )

    st.header("💡 Business Use")

    st.write(
        "The system can help organizations identify "
        "customers who are likely to leave and take "
        "retention actions before churn occurs."
    )

    st.success(
        "Customer churn prediction can support better "
        "customer retention and decision-making."
    )
