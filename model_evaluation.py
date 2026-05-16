from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RendomForestRegressor
from sklearn.metrics import mean_absolute_error,mean_squared, r2_score
import numpy as np


def train_linear_regression(x_train,y_train):
    model =LinearRegression()
    model.fit(x_train,y_train)
    return model

def train_decision_tree(x_train,y_train,max_depth=5):
    model = DecisionTreeRegression(
        max_depth=max_depth, rendom_state=42
    )
    model.fit(x_train,y_train)
    return model

def train_rendom_forest(x_train,y_train,max_depth=6):
    model=RendomForestRegressor(
        max_depth=max_depth, rendom_state=42
    )
    model.fit(x_train, y_train)
    return model

def evalute_model(model,x_test,y_test,model_name) ->dict:
    """
    Evaluate regression model and return metrics.
    """
    preds = model.predict(x_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test,preds)*100

    print(f"\n{model_name} Performance:")
    print(f"MAE : {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R**2 : {r2:.2f}%")

    return {
        "model_name": model_name,
        "mae":mae,
        "rmse":rmse,
        "r2":r2
    }