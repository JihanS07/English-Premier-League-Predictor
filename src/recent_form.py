import pandas as pd
from collections import deque

def add_recent_form(df, window=5, decay=0.9):
    df = df.sort_values("Date").reset_index(drop=True).copy()

    df["PPG_Team1_LastN"] = None
    df["PPG_Team2_LastN"] = None
    df["PPG_Team1_Home_LastN"] = None
    df["PPG_Team1_Away_LastN"] = None
    df["PPG_Team2_Home_LastN"] = None
    df["PPG_Team2_Away_LastN"] = None

    team_stats = {}  # store rolling results with deque

    def compute_ppg(matches):
        if not matches:
            return 0
        total_weighted_points = sum(points * (decay ** idx) for idx, (points, _) in enumerate(matches))
        total_weight = sum(decay ** idx for idx in range(len(matches)))
        return total_weighted_points / total_weight if total_weight > 0 else 0

    for i, row in df.iterrows():
        team1, team2 = row["Team 1"], row["Team 2"]
        ft = str(row["FT"]).replace("–", "-").strip()
        if "-" not in ft:
            continue
        goals1, goals2 = map(int, ft.split("-"))

        if goals1 > goals2:
            pts1, pts2 = 3, 0
        elif goals1 < goals2:
            pts1, pts2 = 0, 3
        else:
            pts1, pts2 = 1, 1

        # initialize deques if missing
        for team in [team1, team2]:
            if team not in team_stats:
                team_stats[team] = {"overall": deque(maxlen=window),
                                    "home": deque(maxlen=window),
                                    "away": deque(maxlen=window)}

        # compute averages BEFORE updating current match
        df.at[i, "PPG_Team1_LastN"] = compute_ppg(team_stats[team1]["overall"])
        df.at[i, "PPG_Team2_LastN"] = compute_ppg(team_stats[team2]["overall"])
        df.at[i, "PPG_Team1_Home_LastN"] = compute_ppg(team_stats[team1]["home"])
        df.at[i, "PPG_Team1_Away_LastN"] = compute_ppg(team_stats[team1]["away"])
        df.at[i, "PPG_Team2_Home_LastN"] = compute_ppg(team_stats[team2]["home"])
        df.at[i, "PPG_Team2_Away_LastN"] = compute_ppg(team_stats[team2]["away"])

        # update stats AFTER match
        team_stats[team1]["overall"].append((pts1, "H"))
        team_stats[team2]["overall"].append((pts2, "A"))
        team_stats[team1]["home"].append((pts1, "H"))
        team_stats[team2]["away"].append((pts2, "A"))

    return df


def add_h2h_points(df, lookback_years=5, decay=0.9):
    df = df.rename(columns=lambda x: x.strip())

    
    team1_col = "Team 1" if "Team 1" in df.columns else "Team1"
    team2_col = "Team 2" if "Team 2" in df.columns else "Team2"

    def compute_ppg_for(teamA, teamB, before):
        # only matches played before this one, otherwise the result leaks into the feature
        matches = df[(((df[team1_col] == teamA) & (df[team2_col] == teamB)) |
                      ((df[team1_col] == teamB) & (df[team2_col] == teamA))) &
                     (df["Date"] < before)]

        if matches.empty:
            return 0.0

        cutoff = matches["Date"].max() - pd.DateOffset(years=lookback_years)
        matches = matches[matches["Date"] >= cutoff]

        total_weighted_points, total_weight = 0, 0

        for _, row in matches.iterrows():
            ft2 = str(row["FT"]).replace("–", "-").strip()
            if "-" not in ft2:
                continue

            s1, s2 = map(int, ft2.split("-"))
            t1, t2 = row[team1_col], row[team2_col]

            if t1 == teamA:
                pts = 3 if s1 > s2 else 1 if s1 == s2 else 0
            else:
                pts = 3 if s2 > s1 else 1 if s1 == s2 else 0

            weight = decay ** ((matches["Date"].max() - row["Date"]).days / 365)
            total_weighted_points += pts * weight
            total_weight += weight

        return total_weighted_points / total_weight if total_weight > 0 else 0

    
    df["PPG_Team1_vs_Team2"] = df.apply(lambda row: compute_ppg_for(row[team1_col], row[team2_col], row["Date"]), axis=1)
    df["PPG_Team2_vs_Team1"] = df.apply(lambda row: compute_ppg_for(row[team2_col], row[team1_col], row["Date"]), axis=1)

    return df
