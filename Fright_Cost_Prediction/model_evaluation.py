from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score,mean_absolute_error,root_mean_squared_error


def train_linear_model(X_train,y_train):

        model=LinearRegression()
        model.fit(X_train,y_train)

        return model

def train_random_model(X_train,y_train,max_depth=5):

        model=RandomForestRegressor(max_depth=max_depth,random_state=42)
        model.fit(X_train,y_train)

        return model

def evaluate_model(model,X_test,y_test,model_name):
        
        y_pred=model.predict(X_test)

        r2=r2_score(y_test,y_pred)*100
        rmse=root_mean_squared_error(y_test,y_pred)
        mae=mean_absolute_error(y_test,y_pred)

        print(f'{model_name} : Performance')
        print(f'r2_score {r2:.2f}')
        print(f'RMSE {rmse:.2f}')
        print(f'MAE {mae:.2f}')

        return {'model_name': model_name,'r2_score': r2, 'RMSE':rmse , 'MAE': mae }
