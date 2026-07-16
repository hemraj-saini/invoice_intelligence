import pandas as pd
import sqlite3
from sklearn.model_selection import train_test_split


def load_vendor_invoice_data(db_path: str):

    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query("SELECT * FROM vendor_invoice", conn)
    conn.close()

    return df


def prepare_feature(df: pd.DataFrame):

    X = df[['Dollars']]
    y = df['Freight']

    return X, y


def split_data(X, y, test_size=0.2, random_state=42):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state
    )

    return X_train, X_test, y_train, y_test