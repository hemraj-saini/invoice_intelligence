import joblib
import pandas as pd


FEATURES = [
        "invoice_quantity",
        "invoice_dollars",
        "freight",
        "days_to_pay",
        "total_brand",
        "total_item_quantity",
        "total_item_dollars"
        ]

def load_models():

        scaler = joblib.load("models/classifier_scaler.pkl")
        model = joblib.load("models/xgboost.pkl")

        return scaler,model

def preprocess_input(data: dict, scaler):

        df = pd.DataFrame([data])

        df = df[FEATURES]

        X_scaled = scaler.transform(df)

        return X_scaled

def predict_invoice(data: dict):

        scaler, model = load_models()

        X = preprocess_input(data, scaler)

        prediction = model.predict(X)[0]

        probability = model.predict_proba(X)[0]

        label = "Flag Invoice" if prediction == 1 else "Normal Invoice"

        confidence = probability[prediction]

        return {
                "prediction": prediction,
                "label": label,
                "confidence": round(confidence * 100, 2)
        }



        