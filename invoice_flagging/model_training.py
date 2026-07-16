from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import joblib

def split_data(final_df,significant_features,test_size=0.2,random_state=42):
        X=final_df[significant_features]
        y=final_df['Cluster']

        return train_test_split(X,y,test_size=test_size,random_state=random_state,stratify=y)

def scale_data(X_train,X_test):

        scaler=StandardScaler()

        X_train_scaled=scaler.fit_transform(X_train)
        X_test_scaled=scaler.transform(X_test)


        # Save model
        
        joblib.dump(scaler, "models/classifier_scaler.pkl")


        return X_train_scaled,X_test_scaled


def train_logistic(X_train_scaled,y_train):

        logistic_model=LogisticRegression(class_weight='balanced')
        logistic_model.fit(X_train_scaled,y_train)

        return logistic_model

def train_random_forest(X_train_scaled,y_train):

        random_model=RandomForestClassifier(class_weight='balanced',random_state=42)
        random_model.fit(X_train_scaled,y_train)

        return random_model

def train_xgboost(X_train_scaled,y_train):

        xgb_model=XGBClassifier(random_state=42,eval_metric="logloss" )
        xgb_model.fit(X_train_scaled,y_train)

        return xgb_model