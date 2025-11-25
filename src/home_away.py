def add_home_away_feature(df):
    # Team 1 is always the home team in your dataset
    df["Home_Away_Team1"] = 1
    df["Home_Away_Team2"] = 0
    return df

