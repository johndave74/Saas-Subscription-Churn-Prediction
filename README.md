# 📊 RavenStack SaaS Churn Prediction Dashboard

An interactive **SaaS Churn Prediction and Analytics Platform** built with **Streamlit** that allows businesses to monitor customer churn, train machine learning models, and visualize subscription and feature usage trends.  

This project provides insights into **why customers leave**, helping businesses proactively reduce churn and improve retention.

---

## 🚀 Features

### 1. Overview
- Provides a **dashboard-style overview** of the SaaS customer base.
- Displays key metrics and visualizations in a clean interface.

### 2. Data Upload
- Upload multiple CSV files (Accounts, Subscriptions, Churn Events, Feature Usage, Support Tickets).
- Option to use default datasets for testing.

### 3. Train Model
- Train a **Random Forest Classifier** to predict customer churn.
- View **accuracy** and **confusion matrix**.
- Model is saved automatically for predictions.

### 4. Predict Churn
- Input customer features (number of features used, support tickets) and get **churn probability**.
- Visual feedback for likely churners.

### 5. Advanced Dashboard
- KPI metrics: **Churn Rate**, **Average Features Used**, **Average Tickets Raised**.
- Subscription trends histogram.
- Customer segmentation pie chart.
- Feature usage vs churn scatter plot.
- Optional dashboard design images.

---

## 🛠️ Technologies Used

- **Python 3.10+**
- **Streamlit** for interactive dashboard.
- **Pandas / NumPy** for data manipulation.
- **Scikit-learn** for ML model (Random Forest).
- **Plotly** for interactive charts.
- **Joblib** for model persistence.

---

## 📂 Project Structure

```

ravenstack-churn/
│
├─ app.py                     # Streamlit application
├─ data/                      # Default CSV datasets
│   ├─ ravenstack_accounts.csv
│   ├─ ravenstack_subscriptions.csv
│   ├─ ravenstack_churn_events.csv
│   ├─ ravenstack_feature_usage.csv
│   └─ ravenstack_support_tickets.csv
├─ model/                     # Saved ML models
│   └─ churn_model.pkl
├─ images/                    # Dashboard and overview images
│   ├─ churn_overview.png
│   └─ churn_dashboard.png
└─ README.md

````

---

## 💻 How to Run

1. Clone the repository:

```bash
git clone https://github.com/your-username/ravenstack-churn.git
cd ravenstack-churn
````

2. Install required dependencies:

```bash
pip install -r requirements.txt
```

3. Run the Streamlit app:

```bash
streamlit run app.py
```

4. Navigate through the sidebar to:

   * Upload data
   * Train the churn model
   * Predict churn for customers
   * Explore advanced dashboard metrics

---

## 📈 Screenshots

**Overview Page**
![Overview](images/churn_overview.png)


**Advanced Dashboard**
![Dashboard](images/churn_dashboard.png)

---

## 🔍 Future Enhancements

* Include **top-risk customer table** and **monthly churn trends**.
* Add **subscription growth analytics** and **retention strategies**.
* Integrate **automated email alerts** for high-risk churn customers.

---

## 📄 License

This project is open-source and free to use under the **MIT License**.
