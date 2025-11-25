import pandas as pd

def add_days_rest(df):
    df = df.sort_values("Date").reset_index(drop=True).copy()
    df["DaysRest_Team1"] = None
    df["DaysRest_Team2"] = None
    df["RestFlag_Team1"] = None
    df["RestFlag_Team2"] = None
    df["RestCode_Team1"] = None
    df["RestCode_Team2"] = None

    last_played = {}

    def rest_flag(days):
        if days is None:
            return "NoPrevMatch", -1
        elif days <= 3:
            return "ShortRest", 0
        elif days <= 7:
            return "NormalRest", 1
        else:
            return "LongRest", 2

    for i, row in df.iterrows():
        date = row["Date"]
        team1, team2 = row["Team 1"], row["Team 2"]

        # Team 1 rest
        if team1 in last_played:
            days_rest = (date - last_played[team1]).days
            flag, code = rest_flag(days_rest)
            df.at[i, "DaysRest_Team1"] = days_rest
            df.at[i, "RestFlag_Team1"] = flag
            df.at[i, "RestCode_Team1"] = code
        else:
            df.at[i, "DaysRest_Team1"] = None
            df.at[i, "RestFlag_Team1"] = "NoPrevMatch"
            df.at[i, "RestCode_Team1"] = -1

        # Team 2 rest
        if team2 in last_played:
            days_rest = (date - last_played[team2]).days
            flag, code = rest_flag(days_rest)
            df.at[i, "DaysRest_Team2"] = days_rest
            df.at[i, "RestFlag_Team2"] = flag
            df.at[i, "RestCode_Team2"] = code
        else:
            df.at[i, "DaysRest_Team2"] = None
            df.at[i, "RestFlag_Team2"] = "NoPrevMatch"
            df.at[i, "RestCode_Team2"] = -1

        last_played[team1] = date
        last_played[team2] = date

    return df


