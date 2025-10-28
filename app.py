# app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

# ======== APP CONFIG ========
st.set_page_config(page_title="RavenStack Churn Dashboard", page_icon="📊", layout="wide")

st.markdown(
    """
    <style>
        .main { background-color: #F9FAFB; }
        h1, h2, h3, h4 { color: #1E293B; }
        .block-container { padding-top: 2rem; padding-bottom: 2rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ======== SIDEBAR NAVIGATION ========
page = st.sidebar.radio(
    "Navigation",
    ["🏠 Overview", "📂 Data Upload", "🧠 Train Model", "🔍 Predict Churn", "📊 Dashboard"]
)

# ======== HELPER FUNCTIONS ========
@st.cache_data
def load_data():
    try:
        accounts = pd.read_csv("SaaS subscription & Churn Analytics/ravenstack_accounts.csv")
        subscriptions = pd.read_csv("SaaS subscription & Churn Analytics/ravenstack_subscriptions.csv")
        churn_events = pd.read_csv("SaaS subscription & Churn Analytics/ravenstack_churn_events.csv")
        feature_usage = pd.read_csv("SaaS subscription & Churn Analytics/ravenstack_feature_usage.csv")
        support_tickets = pd.read_csv("SaaS subscription & Churn Analytics/ravenstack_support_tickets.csv")
        
        return accounts, subscriptions, churn_events, feature_usage, support_tickets
    except Exception as e:
        st.error(f"Error loading default data: {e}")
        return None, None, None, None, None

def preprocess_data(accounts, subscriptions, churn_events, feature_usage, support_tickets):
    # Merge the accounts and the subscriptionscription table
    df = accounts.merge(
        subscriptions, 
        on='account_id', 
        how='left', 
        suffixes=('_accounts', '_subscriptions')
    )

    # Merge to the Churn events
    churn_flags = churn_events.groupby('account_id')['churn_date'].max().reset_index()
    churn_flags['churn_flag'] = 1 
    df = df.merge(
        churn_flags[
            ['account_id', 'churn_flag', 'churn_date']], 
            on='account_id', 
            how='left')
    df['churn_flag'].fillna(0, inplace=True)

    # Merge to the feature_usage

    feature_summary = feature_usage.groupby('subscription_id').agg({
        'usage_id': 'nunique',
        'usage_count': 'sum',
        'usage_date': 'max'
    }).reset_index().rename(columns={
        'usage_id': 'num_features',
        'usage_count': 'total_usage'
    })
    # Add to the df
    df = df.merge(feature_summary, on='subscription_id', how='left')

    # Merging the support_ticket
    support_summary = support_tickets.groupby('account_id').agg({
        'ticket_id': 'count',
        'resolution_time_hours': 'mean'
    }).reset_index().rename(columns = {
        'ticket_id': 'num_tickets',
        'resolution_time_hours': 'avg_resolution_time'
    })
    df = df.merge(support_summary, on='account_id', how='left')


    # Clean columns
    date_cols = ['signup_date', 'start_date', 'end_date', 'usage_date', 'churn_date']
    for col in date_cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col])

    # Derive new features
    df['tenure_days'] = (datetime.now() - df['signup_date']).dt.days
    df['tenure_months'] = df['tenure_days'] / 30
    df['is_active_acc'] = np.where(df['churn_flag_accounts'] == True, 1, 0)
    df['is_active_sub'] = np.where(df['churn_flag_accounts'] == True, 1, 0)

    # Revenue calculation
    df['total_revenue'] = df['mrr_amount'] * df['tenure_months']
    
    
    df["num_features"] = df["num_features"].fillna(0)
    df["num_tickets"] = df["num_tickets"].fillna(0)
    # df["is_churned"] = df["is_churned"].fillna(0).astype(int)   
    
    return df

def train_model(df):
    
    # Select features
    X = df[['mrr_amount', 'tenure_months', 
             'num_features', 'total_usage', 
             'num_tickets', 'avg_resolution_time']]

    y = df['churn_flag_accounts']

    # Training
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    cm = confusion_matrix(y_test, preds)

    joblib.dump(model, "churn_model.pkl")
    return model, acc, cm

# ======== PAGES ========

if page == "🏠 Overview":
    st.title("📊 RavenStack Churn Prediction Dashboard")
    st.markdown("""
    Welcome to **RavenStack Churn Dashboard**!  
    This platform allows you to analyze customer churn, train machine learning models, and monitor key subscriptionscription metrics.
    """)
    st.image("SaaS subscription & Churn Analytics\churn_overview.jpg", use_container_width=True)

elif page == "📂 Data Upload":
    st.header("📂 Upload CSV Data")
    uploaded_files = st.file_uploader("Upload RavenStack CSV files", type="csv", accept_multiple_files=True)

    if uploaded_files:
        data_dict = {f.name: pd.read_csv(f) for f in uploaded_files}
        st.success("✅ Files uploaded successfully!")
        for name, df in data_dict.items():
            st.subheader(name)
            st.dataframe(df.head())
    else:
        st.info("No files uploaded — loading default data.")
        accounts, subscriptions, churn_events, feature_usage, support_tickets = load_data()
        if accounts is not None:
            st.success("✅ Default data loaded!")
            st.write("Accounts Data Preview:")
            st.dataframe(accounts.head())
            st.write("Subscription Data Preview:")
            st.dataframe(subscriptions.head())
            st.write("Event Churn Data Preview:")
            st.dataframe(churn_events.head())
            st.write("Feature Usage Data Preview:") 
            st.dataframe(feature_usage.head())
            st.write("Support Ticket Data Preview:")
            st.dataframe(support_tickets.head())

elif page == "🧠 Train Model":
    st.header("🧠 Train Churn Model")
    accounts, subscriptions, churn_events, feature_usage, support_tickets = load_data()
    if accounts is not None:
        df = preprocess_data(accounts, subscriptions, churn_events, feature_usage, support_tickets)
        st.write("Dataset preview:")
        st.dataframe(df.head())

        model, acc, cm = train_model(df)
        st.success(f"✅ Model trained successfully with accuracy: **{acc:.2f}**")

        fig = px.imshow(cm, text_auto=True, color_continuous_scale="blues", title="Confusion Matrix")
        st.plotly_chart(fig, use_container_width=True)

elif page == "🔍 Predict Churn":
    st.header("🔍 Predict Customer Churn")
    model = joblib.load("SaaS Subscription & Churn Analytics/churn_model.pkl")
    st.success("✅ Model loaded!")

    mrr_amount = st.number_input("Number of features used", min_value=0, max_value=100000)
    tenure_months = st.number_input("Number of tenure_months", min_value=0, max_value=500)
    num_features = st.number_input("Number of Features", min_value=0, max_value=200)
    total_usage = st.number_input("Number of Usage", min_value=0, max_value=50)
    num_tickets = st.number_input("Number of support tickets", min_value=0, max_value=20)
    avg_resolution_time = st.number_input("Number of average of Resolution time", min_value=0, max_value=300)



    if st.button("Predict"):
        X_new = pd.DataFrame([[mrr_amount, tenure_months, num_features,total_usage, num_tickets, avg_resolution_time]], 
                             columns=["mrr_amount", "tenure_months" ," num_features","total_usage", "num_tickets", "avg_resolution_time"])
        # pred = model.predict(X_new)[0]
        # proba = model.predict_proba(X_new)[0][1]

        # Evaluate
        pred = model.predict(X_new)
        proba = model.predict_proba(X_new)[:,1]

        st.metric("Churn Probability", f"{proba*100:.1f}%")
        if pred == 1:
            st.error("⚠️ This customer is likely to churn.")
        else:
            st.success("✅ This customer is likely to stay.")

elif page == "📊 Dashboard":
    st.header("📊 Advanced Churn Analytics Dashboard")
    accounts, subscriptions, churn_events, feature_usage, support_tickets = load_data()
    df = preprocess_data(accounts, subscriptions, churn_events, feature_usage, support_tickets)

    # KPI Metrics
    col1, col2, col3 = st.columns(3)
    col1.metric("Churn Rate", f"{df['is_churned'].mean():.2%}")
    col2.metric("Avg Features Used", f"{df['num_features'].mean():.1f}")
    col3.metric("Avg Tickets Raised", f"{df['num_tickets'].mean():.1f}")

    # subscriptions Trends
    st.subheader("📈 subscriptions Length Distribution")
    fig1 = px.histogram(df, x="subscriptions_length", nbins=12, title="subscriptions Length Distribution", color_discrete_sequence=["#636EFA"])
    st.plotly_chart(fig1, use_container_width=True)

    # Customer Segments
    st.subheader("🧩 Customer Segments by subscriptions")
    df['segment'] = pd.cut(df['subscriptions_length'], bins=[0,12,24,36], labels=["0-12m","13-24m","25-36m"])
    seg_counts = df['segment'].value_counts().reset_index()
    seg_counts.columns = ['Segment','Count']
    fig2 = px.pie(seg_counts, names='Segment', values='Count', title="Customer Segments")
    st.plotly_chart(fig2, use_container_width=True)

    # Feature Usage vs Churn
    st.subheader("🔍 Feature Usage vs Tickets")
    fig3 = px.scatter(df, x="num_features", y="num_tickets", color="is_churned", 
                      color_continuous_scale=px.colors.sequential.Viridis,
                      title="Features vs Tickets vs Churn")
    st.plotly_chart(fig3, use_container_width=True)

    st.image("images/churn_dashboard.png", use_column_width=True)
