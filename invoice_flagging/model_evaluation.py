from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)
import matplotlib.pyplot as plt
import pandas as pd

def evaluate_model(model,X_test,y_test,model_name):
        
        y_pred=model.predict(X_test)

        result = {
                "Model": model_name,
                "Accuracy": accuracy_score(y_test, y_pred),
                "Precision": precision_score(y_test, y_pred, average="weighted"),
                "Recall": recall_score(y_test, y_pred, average="weighted"),
                "F1 Score": f1_score(y_test, y_pred, average="weighted")
        }

        return result
        
def classification_report_table(model, X_test, y_test):

        y_pred=model.predict(X_test)

        result=classification_report(y_test,y_pred)

        return result

def confusion_matrix_plot(model, X_test, y_test):

        y_pred = model.predict(X_test)

        cm = confusion_matrix(y_test, y_pred)

        disp = ConfusionMatrixDisplay(confusion_matrix=cm)

        disp.plot(cmap="Blues")

        plt.title(type(model).__name__)
        plt.show()

def compare_models(results):
        

        comparison = pd.DataFrame(results)

        comparison = comparison.sort_values(by="F1 Score",ascending=False)

        return comparison

def select_best_model(comparison):

        best_model_name = comparison.iloc[0]["Model"]

        return best_model_name

        

        