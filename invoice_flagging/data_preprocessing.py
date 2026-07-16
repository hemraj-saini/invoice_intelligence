import joblib
from pathlib import Path
import sqlite3
import pandas as pd
from sklearn.preprocessing import StandardScaler

def load_invoice_data(df_path : str):

        conn = sqlite3.connect(df_path)

        query="""

        with purchases_agg as(

                select 
                p.PONumber,
                count(distinct(p.Brand)) as Total_Brand,
                sum(p.Quantity) as Total_item_Quantity,
                sum(p.Dollars) as Total_item_Dollars,
                avg(julianday(p.ReceivingDate)-julianday(PODate)) as avg_receiving_delay

                from purchases p
                group by p.PONumber 
        )

        select 
        vi.PONumber,
        vi.Quantity as invoice_quantity,
        vi.Dollars as invoice_Dollars,
        vi.Freight,
        (julianday(vi.InvoiceDate)-julianday(vi.PoDate)) as days_po_to_invoice,
        (julianday(vi.PayDate)-julianday(vi.InvoiceDate)) as days_to_pay,
        
        pa.Total_Brand,
        pa.Total_item_Quantity,
        pa.Total_item_Dollars,
        pa.avg_receiving_delay
        
        from vendor_invoice vi

        left join purchases_agg pa

        on vi.PONumber = pa.PONumber

        """

        df=pd.read_sql_query(query,conn)
        conn.close()

        return df

def clean_data(df):

        # Remove duplicate rows
        df = df.drop_duplicates()

        # Standardize column names
        df.columns = (
                df.columns
                .str.strip()
                .str.lower()
                .str.replace(" ", "_")
                .str.replace("-", "_")
            )

        # Remove extra spaces from string columns
        for col in df.select_dtypes(include="object").columns:
                df[col] = df[col].str.strip()

        return df


def validate_data(df):

        errors = []
        
        # Check if DataFrame is empty
        
        if df.empty:
                raise ValueError("Dataset is empty.")

        # Missing Values
        
        null_count = df.isnull().sum()
        null_count = null_count[null_count > 0]

        if not null_count.empty:
                errors.append(
                    "Missing values found:\n" + null_count.to_string()
                )

        # Negative Values
        
        for col in ["quantity", "dollars"]:
                if col in df.columns:
                        
                        negative_count = (df[col] < 0).sum()

                        if negative_count > 0:
                                errors.append(f"{negative_count} negative values found in '{col}'.")

        # Stop Pipeline
        if errors:
                raise ValueError("\n\n".join(errors))


        return df
def get_features(df):

        X = df.drop(columns="ponumber")
        return X

def scale_features(X):

        scaler = StandardScaler()

        X_scaled = scaler.fit_transform(X)
        X_scaled=pd.DataFrame(X_scaled,columns=X.columns ,index=X.index )
        # Folder create if it doesn't exist
        Path("models").mkdir(exist_ok=True)

        # Save model
        
        joblib.dump(scaler, "models/cluster_scaler.pkl")

        return X_scaled
        