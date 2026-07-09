import pandas as pd
import numpy as np
import fastf1 as f1
import os


cache_path = os.path.join(os.getcwd(), "data_cache")
os.makedirs(cache_path, exist_ok=True)
f1.Cache.enable_cache(cache_path)


team_key = {
        "mercedes": 1,
        "ferrari": 2,
        "mclaren": 3,
        "red_bull": 4,
        "haas": 5,
        "rb": 6,
        "audi": 7,
        "alpine": 8,
        "williams": 9,
        "cadillac": 10,
        "aston_martin": 11
    }







def get_session_table(race_name, race_num):
    # print(race_name)
    race = f1.get_session(2026, race_name, "R")
    race.load(laps=True, telemetry=True, weather=False, messages=False)

    results = race.results
    # ['DriverNumber', 'BroadcastName', 'Abbreviation', 'DriverId', 'TeamName',
    #    'TeamColor', 'TeamId', 'FirstName', 'LastName', 'FullName',
    #    'HeadshotUrl', 'CountryCode', 'Position', 'ClassifiedPosition',
    #    'GridPosition', 'Q1', 'Q2', 'Q3', 'Time', 'Status', 'Points', 'Laps']
    # print(results.columns)
    # print(results.head())
    # print(results["ClassifiedPosition"])

    quali = f1.get_session(2026, race_name, "Q")
    quali.load(laps=True, telemetry=True, weather=False, messages=False)
    quali_results = quali.results

    

    race_df = pd.DataFrame()
    race_df["driver"] = results["Abbreviation"]
    race_df["finished"] = results["Status"].apply(lambda x: 1 if x == "Finished" or x == "Lapped" else 0)
    race_df["race"] = race_num
    race_df["target"] = results["Position"]
    race_df["team_points"] = results.groupby("TeamId")["Points"].transform(lambda x: x.sum())
    race_df["teamID"] = results["TeamId"]
    race_df["started"] = results["GridPosition"].apply(lambda x: 1 if x > 0 else 0)
    race_df["finish_position"] = np.where(race_df["finished"] == 1, results["Position"], np.nan)
    # print(results["Status"])
    # print(race_df)


    # print(results[["Position", "Abbreviation"]])

    q_df = pd.DataFrame()
    q_df["driver"] = quali_results["Abbreviation"]
    q_df["qualiPos"] = quali_results["Position"]

    df = pd.merge(race_df, q_df, on="driver", how="left")
    df["qualiPos"] = df["qualiPos"].fillna(df["qualiPos"].max() + 1)

    return df












def gen_dataset():
    sessions = f1.get_event_schedule(2026)
    # print(sessions.columns)
    # print(sessions["EventName"])
    last_race_num = sessions[
        (sessions["RoundNumber"] >= 1) & (sessions["EventDate"] <= pd.Timestamp.now())
    ].iloc[-1]["RoundNumber"]
    data = pd.DataFrame()
    for idx, row in sessions[["RoundNumber", "EventName", "EventDate"]].iterrows():
        # R1 = Australain, R2 = Japan, R3 = China, R4 = Miami...
        if row["RoundNumber"] <= 0 or row["EventDate"] > pd.Timestamp.now() or row["RoundNumber"] == last_race_num:
            continue
        
        race_name = row["EventName"].replace(" Grand Prix", "")
        temp = get_session_table(race_name, row["RoundNumber"])
        session = f1.get_session(2026, race_name, "R")
        clean_air = get_clean_air_pace(session)
        # print(f"Clean Air:\n{clean_air}")
        # print(f"Temp:\n{temp}")
        

        temp = pd.merge(temp, clean_air, on="driver", how="left")
        data = pd.concat([data, temp], ignore_index=True)
        # print(f"Race Data:\n{data}")
    
    data = data.sort_values(['driver', 'race'])
    data["races_started"] = data.groupby("driver")["started"].cumsum()
    data["cummulative_finish"] = data.groupby("driver")['finished'].cumsum() / data["races_started"]

    # get recent form but excluding races where dnfed
    print(data.columns)
    data["recent_form"] = (
        data.groupby("driver")["finish_position"]
        .transform(
            lambda x: x.ewm(span=5, adjust=False, ignore_na=True).mean()
        )
    )

    n_drivers = data["driver"].nunique()
    data["recent_form"] = (n_drivers + 1) - data["recent_form"]
    data["recent_form"] = (data["recent_form"] - 1) / (n_drivers - 1)
    data["recent_form"] = data["recent_form"].fillna(data["recent_form"].median())

    data["qualiPos"] = (n_drivers + 1) - data["qualiPos"] 
    data["qualiPos"] = (data["qualiPos"] - 1) / (n_drivers - 1) 

    team_pts = data.groupby(["teamID", "race"])["team_points"].mean().reset_index()
    team_pts = team_pts.sort_values("race")
    team_pts["team_points"] = team_pts.groupby("teamID")["team_points"].cumsum()
    team_pts["team_points"] = team_pts["team_points"] / (team_pts['race'] * 43)

    data = data.drop(columns=["team_points"])
    data = pd.merge(data, team_pts, on=["teamID", "race"], how="left")

    data["cleanairtime"] = data.groupby("race")["cleanairtime"].transform(lambda x: (x - x.mean()) / x.std())
    data["cleanairtime"] = data.groupby("driver")["cleanairtime"].shift(1)
    data["cleanairtime"] = data.groupby("driver")["cleanairtime"].transform(lambda x: x.fillna(x.mean()))
    data["cleanairtime"] = data["cleanairtime"].fillna(0)
    print(data)

    return data

















def get_current_race_quali():
    print("_______________________________________")
    print("GETTING QUALI STATS")
    print("_______________________________________")
    sessions = f1.get_event_schedule(2026)

    now = pd.Timestamp.now()
    current_race = sessions[sessions["EventDate"] <= now + pd.Timedelta(days=2)]["EventName"].values[-1].replace(" Grand Prix", "")

    quali = f1.get_session(2026, current_race, "Q")
    quali.load(laps=True, telemetry=True, weather=False, messages=False)
    quali_results = quali.results

    q_df = pd.DataFrame()
    q_df["driver"] = quali_results["Abbreviation"]
    q_df["qualiPos"] = quali_results["Position"]
    q_df["qualiPos"] = (22 + 1) - q_df["qualiPos"]  
    q_df["qualiPos"] = (q_df["qualiPos"] - 1) / (22 - 1)  

    return q_df

def get_clean_air_pace(session):
    # 'Time', 'Driver', 'DriverNumber', 'LapTime', 'LapNumber', 'Stint',
    #    'PitOutTime', 'PitInTime', 'Sector1Time', 'Sector2Time', 'Sector3Time',
    #    'Sector1SessionTime', 'Sector2SessionTime', 'Sector3SessionTime',
    #    'SpeedI1', 'SpeedI2', 'SpeedFL', 'SpeedST', 'IsPersonalBest',
    #    'Compound', 'TyreLife', 'FreshTyre', 'Team', 'LapStartTime',
    #    'LapStartDate', 'TrackStatus', 'Position', 'Deleted', 'DeletedReason',
    #    'FastF1Generated', 'IsAccurate'
    session.load(laps=True, telemetry=True, weather=False, messages=False)
    # print(session.laps.columns)
    # print(session.laps[["Driver", "Time", "LapStartTime", "Position", "TyreLife", "Compound", "FreshTyre"]].head(20))
    # 1. Each driver's lap times
    # 2. The gap to the car ahead each lap - (Time(position - 1)) - (Time(position))
    # 3. Filter to only clean air laps - if gap is > 2 seconds
    # 4. Average those lap times - avg(clean air lap times)
    # 5. Z-score normalize

    lap_data = session.laps[["Driver", "Time", "LapStartTime", "Position", "LapNumber", 'LapTime', "TyreLife", "Compound", "TrackStatus"]]
    lap_data = lap_data.sort_values(["LapNumber", "Position"])
    # print(f"Lap data:\n{lap_data}")
    gap = pd.DataFrame()
    gap['gap'] = lap_data.groupby("LapNumber")["Time"].diff().fillna(pd.Timedelta(seconds=0))
    gap["driver"] = lap_data["Driver"]
    gap["laptime"] = lap_data["LapTime"]
    gap["position"] = lap_data["Position"]
    gap["tyre_life"] = lap_data["TyreLife"]
    gap["compound"] = lap_data["Compound"]
    gap["status"] = lap_data["TrackStatus"]
    # print(f"Gap data:\n{gap}")
    # print(gap["Gap"].describe())
    
    filtered = gap[(((gap["gap"] > pd.Timedelta(seconds=1.5)) | (gap["position"] == 1)) & (gap["tyre_life"] <= 10) & (~gap["status"].str.contains("4|5|6|7")))]

    clean_air_time = pd.DataFrame()
    clean_air_time["cleanairtime"] = filtered["laptime"]
    clean_air_time["driver"] = filtered["driver"]
    clean_air_time["cleanairtime"] = pd.to_timedelta(clean_air_time["cleanairtime"]).dt.total_seconds()
    clean_air_time['compound'] = gap["compound"]
    # print(f"Clean Air Time:\n{clean_air_time[["driver", "cleanairtime"]]}")

    avg_clean_air_time = clean_air_time.groupby(["driver", 'compound'])["cleanairtime"].mean()
    avg_clean_air_time = avg_clean_air_time.groupby("driver").mean()
    # print(f"Average Clean Air:\n {avg_clean_air_time}")
    return avg_clean_air_time



















def get_fastest_lap():
    events = f1.get_event_schedule(2026)
    fastest = {
        "driver": None,
        "lap": None
    }

    for idx, row in events[["RoundNumber", "EventDate", "EventName"]].iterrows():
        #check if the event has not happened yet, if so stop checking
        if row["EventDate"] > pd.Timestamp.now():
            break
        if row["RoundNumber"] < 1:
            continue

        # get session data
        sessionData = f1.get_session(2026, row["EventName"].replace(" Grand Prix", ""), "R")
        sessionData.load(laps=True, telemetry=False, weather=False, messages=False)
        # get lap data
        lapData = sessionData.laps
        laps = lapData.dropna(subset=["LapTime"])
        # get fastest lap in this race
        race_fastest = laps.loc[laps["LapTime"].idxmin()]
        # print(race_fastest[["LapTime", "Driver"]])
        if fastest["lap"] is None or str(race_fastest["LapTime"]) < fastest["lap"]:
            fastest["driver"] = race_fastest["Driver"]
            fastest["lap"] = str(race_fastest["LapTime"])
        
    fastest["lap"] = fastest["lap"][7:]
    return fastest

        



if __name__ == "__main__":
    
    gen_dataset()
    # print(get_current_race_quali())
    # get_clean_air_pace("Chinese")
    # print(get_fastest_lap())
    print("Starting things up...")