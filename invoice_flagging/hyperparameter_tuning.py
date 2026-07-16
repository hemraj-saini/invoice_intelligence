from sklearn.model_selection import RandomizedSearchCV
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

import joblib

def tune_xgboost(X_train, y_train):

        params = {

                "n_estimators":[100,200,300],

                "max_depth":[3,5,7],

                "learning_rate":[0.01,0.05,0.1],

                "subsample":[0.8,1.0],

                "colsample_bytree":[0.8,1.0]

        }

        search = RandomizedSearchCV(

                estimator=XGBClassifier(random_state=42,eval_metric="logloss"),
                param_distributions=params,

                n_iter=10,

                scoring="f1_weighted",

                cv=5,

                random_state=42,

                n_jobs=-1

        )

        search.fit(X_train,y_train)

        joblib.dump(search,'models/xgboost.pkl')

        return search.best_estimator_


def tune_random_forest(X_train, y_train):

        params = {
                "n_estimators": [50, 100, 200, 300],
                "max_depth": [None, 5, 10, 20],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4],
                "max_features": ["sqrt", "log2"],
                "class_weight": [None, "balanced"]
        }

        search = RandomizedSearchCV(
                
                estimator=RandomForestClassifier(
                    random_state=42
                ),
                param_distributions=params,
                n_iter=20,
                scoring="f1_weighted",
                cv=5,
                random_state=42,
                n_jobs=-1
        )

        search.fit(X_train, y_train)

        joblib.dump(search,'models/random_forest.pkl')

        return search.best_estimator_

def tune_logistic(X_train, y_train):

        params = {
                "C": [0.001, 0.01, 0.1, 1, 10, 100],
                "penalty": ["l2"],
                "solver": ["lbfgs", "liblinear"],
                "class_weight": [None, "balanced"]
        }

        search = RandomizedSearchCV(
                estimator=LogisticRegression(
                        random_state=42,
                        max_iter=1000
                ),
                param_distributions=params,
                n_iter=10,
                scoring="f1_weighted",
                cv=5,
                random_state=42,
                n_jobs=-1
        )

        search.fit(X_train, y_train)

        joblib.dump(search,'models/logistic.pkl')
        return search.best_estimator_
        