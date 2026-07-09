from xml.parsers.expat import model

from sklearn.model_selection import TimeSeriesSplit
import xgboost as xgb
from sklearn.metrics import mean_absolute_error
import pandas as pd
import f1 as f1
import joblib
import numpy as np



# is the number of races completed so far
def train_model():
    

    data = f1.gen_dataset()
    X, Y = data[["cummulative_finish", "recent_form", "qualiPos", "cleanairtime", "team_points"]], data["target"]
    tscv = TimeSeriesSplit(n_splits=3)

    splits = list(tscv.split(X))
    train_index, test_index = splits[-1]  # use final fold
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    Y_train, Y_test = Y.iloc[train_index], Y.iloc[test_index]

    # Best MAE: 3.4
    predictions = []
    models = []

    for seed in range(100):
        model = xgb.XGBRegressor(
            max_depth=3,
            n_estimators=50,
            eta=0.05,
            objective="reg:squarederror", 
            reg_lambda=3,
            gamma=0.5,
            min_child_weight=5,
            subsample=0.8,
            colsample_bytree=0.8,  
            seed=seed
        )

        model.fit(X_train, Y_train)

        pred = model.predict(X_test)
        predictions.append(pred)
        models.append(model)

    final_prediction = np.mean(predictions, axis=0)
    mae = mean_absolute_error(Y_test, final_prediction)

    print(f"Training Results\n --------------- \n")
    for index, i in enumerate(X_test.index):
        print(f"Driver: {data.loc[i]['driver']} | Actual: {Y_test[i]} | Predicted: {final_prediction[index]}")
    print(f"{X_test} \nMAE: {mae}")
    importances = np.mean([m.feature_importances_ for m in models], axis=0)
    print(importances)
    print(data.shape)
    joblib.dump(models, "models.joblib")



def predict_race():
    models = joblib.load("models.joblib")

    # find the cum_finish for each driver up to this race and get their team
    data = f1.gen_dataset()
    cum_finish = data.groupby("driver")['cummulative_finish'].last()
    cum_finish = cum_finish.reset_index()

    #Team, quali position, and driver id features
    quali_pos = f1.get_current_race_quali()

    #Clean air race pace feature
    field_mean = data['cleanairtime'].mean()
    clean_air = data.groupby("driver")['cleanairtime'].mean()
    clean_air = clean_air.reindex(quali_pos['driver']).fillna(field_mean).reset_index()
    clean_air.columns = ['driver', 'cleanairtime']

    team_points = data.groupby("driver")["team_points"].last().reset_index()

    recent_form = data.groupby("driver")["recent_form"].last().reset_index()

    x = pd.DataFrame()
    x = pd.merge(cum_finish, quali_pos, on="driver", how="left")
    x = pd.merge(x, clean_air, on="driver", how='left')
    x = pd.merge(x, team_points, on="driver", how='left')
    x = pd.merge(x, recent_form, on="driver", how="left")

    predictions = []
    for model in models:
        y = model.predict(x[["cummulative_finish", "recent_form", "qualiPos", "cleanairtime", "team_points"]])
        predictions.append(y)
        
    x["predicted"] = np.mean(predictions, axis=0)
    x = x.sort_values(["predicted", "qualiPos"])



    res = []
    print(f"{x} \n")
    print(f"Results\n---------------------------------------------")
    for index, i in enumerate(x.index):
        print(f"{index + 1}. Driver: {x.loc[i]["driver"]} | Predicted: {x.loc[i]["predicted"]}")
        res.append({
            "driverName": x.loc[i]["driver"],
            "position": round(float(x.loc[i]["predicted"]), 2)
        })

    return res


    
if __name__ == "__main__":
    print("What are we doing today? \n 1. Train model \n 2. Predict next race \n 3. Both")
    options = input()
    if options == "1":
        print("Starting training...")
        train_model()
    elif options == "2":
        print("Starting prediction...")
        predict_race()
    else:
        print("Starting training...")
        train_model()
        print("Starting prediction...")
        predict_race()