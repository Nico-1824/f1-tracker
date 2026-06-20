from sklearn.model_selection import TimeSeriesSplit
import xgboost as xgb
from sklearn.metrics import mean_absolute_error
import pandas as pd
import f1 as f1
import joblib



# is the number of races completed so far
def train_model():
    

    data = f1.gen_dataset()
    X, Y = data[["cummulative_finish", "recent_form", "qualiPos", "cleanairtime", "team_points"]], data["target"]
    tscv = TimeSeriesSplit(n_splits=3)

    splits = list(tscv.split(X))
    train_index, test_index = splits[-1]  # use final fold
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    Y_train, Y_test = Y.iloc[train_index], Y.iloc[test_index]

    # Best MAE: 2.756
    model = xgb.XGBRegressor(
        max_depth=3,
        n_estimators=200,
        eta=0.05,
        objective="reg:squarederror", 
        reg_lambda=3,
        gamma=0.5,
        min_child_weight=5,
        subsample=0.8
    )

    model.fit(X_train, Y_train)

    pred = model.predict(X_test)
    mae = mean_absolute_error(Y_test, pred)

    print(f"Training Results\n --------------- \n")
    for index, i in enumerate(X_test.index):
        print(f"Driver: {data.loc[i]["driver"]} | Actual: {Y_test[i]} | Predicted: {pred[index]}")
    print(f"{X_test} \nMAE: {mae}")
    print(model.feature_importances_)
    joblib.dump(model, "model.joblib")



def predict_race():
    model = joblib.load("model.joblib")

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

    team_points = data.groupby("driver")["team_points"].mean()

    recent_form = data.groupby("driver")["recent_form"].last().reset_index()

    x = pd.DataFrame()
    x = pd.merge(cum_finish, quali_pos, on="driver", how="left")
    x = pd.merge(x, clean_air, on="driver", how='left')
    x = pd.merge(x, team_points, on="driver", how='left')
    x = pd.merge(x, recent_form, on="driver", how="left")

    y = model.predict(x[["cummulative_finish", "recent_form", "qualiPos", "cleanairtime", "team_points"]])

    x["predicted"] = y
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