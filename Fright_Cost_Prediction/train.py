import joblib
from pathlib import Path
from preprocessing import load_vendor_invoice_data,prepare_feature,split_data
from model_evaluation import train_linear_model,train_random_model,evaluate_model

def main():

        db_path='Data/inventory.db'
        make_dir=Path('model')
        make_dir.mkdir(exist_ok=True)

        #load data

        df= load_vendor_invoice_data(db_path)

        #prepare data

        X,y=prepare_feature(df)

        #split data

        X_train,X_test,y_train,y_test=split_data(X,y)

        #train model

        linear_model=train_linear_model(X_train,y_train)
        random_model=train_random_model(X_train,y_train)

        #evaluate model

        results=[]
        results.append(evaluate_model(linear_model,X_test,y_test,'Linear Regression'))
        results.append(evaluate_model(random_model,X_test,y_test,'Random Forest Regression'))

        #select best model(lowest MAE)

        best_model_info=min(results,key=lambda x:x['mae'])
        best_model_name=best_model_info['model_name']

        best_model={
        'Linear Regression':linear_model,
        'Random Forest Regression': random_model }[best_model_name]

        # save best model

        model_path = make_dir /'predict_freight_model.pkl'
        joblib.dump(best_model,model_path)

        print(f'Best Model Save : {best_model_name}')
        print(f'Model Path : {model_path}')

if __name__ == "__main__" :
        main()
