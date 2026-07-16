# Invoice Intelligence

An AI-powered invoice analytics application built with **Python**, **Machine Learning**, and **Streamlit**. The application helps businesses automate freight cost estimation and identify potentially suspicious invoices using predictive models.

---

## Features

### Freight Cost Prediction
- Predict expected freight cost from purchase information.
- Real-time prediction through an interactive Streamlit interface.
- Download prediction results as CSV.

### Invoice Flagging
- Detect potentially suspicious invoices.
- Generate confidence score for each prediction.
- Interactive dashboard with downloadable reports.

---

---

## Live Demo

Try the Streamlit application:

**https://invoiceintelligence-5th.streamlit.app/**

---

## Dataset

The original dataset is not included in this repository due to file size limitations and licensing/privacy considerations.

If you need the dataset for learning, testing, or research purposes, feel free to contact me at:

**Email:** hrdynordx@gmail.com

---

## Project Structure

```
Invoice_Intelligence/
│
├── app.py
├── requirements.txt
├── README.md
│
├── pages/
│   ├── 1_Freight_Cost_Prediction.py
│   └── 2_Invoice_Flagging.py
│
├── Fright_Cost_Prediction/
│   ├── data/
│   ├── models/
│   ├── preprocessing.py
│   ├── model_evaluation.py
│   └── train.py
│
├── invoice_flagging/
│   ├── data/
│   ├── models/
│   ├── data_preprocessing.py
│   ├── clustering.py
│   ├── cluster_validation.py
│   ├── model_training.py
│   ├── hyperparameter_tuning.py
│   ├── predict.py
|   ├── model_evaluation.py
│   └── main.py
```

---

## Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Streamlit
- Joblib

---

## Machine Learning Workflow

### Freight Cost Prediction

- Data Collection
- Data Preprocessing
- Feature Engineering
- Model Training
- Model Evaluation
- Model Serialization
- Streamlit Deployment

### Invoice Flagging

- Data Collection
- Data Preprocessing
- Customer Clustering
- Feature Engineering
- Model Training
- Hyperparameter Tuning
- Model Evaluation
- Model Serialization
- Streamlit Deployment

---

## Installation

Clone the repository

```bash
git clone https://github.com/your-username/Invoice_Intelligence.git
```

Move to the project directory

```bash
cd Invoice_Intelligence
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the application

```bash
streamlit run app.py
```

---

## Future Improvements

- Explainable AI (SHAP)
- Batch invoice prediction
- REST API using FastAPI
- Docker deployment
- Cloud deployment on AWS or Azure
- Automated model retraining

---

## Author

Hemraj Saini

Junior Data Scientist
