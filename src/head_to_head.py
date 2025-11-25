import pandas as pd 

def head_to_head(df, team1, team2, lookback_years=5, decay=0.9):
    matches = df[((df["Team 1"] == team1) & (df["Team 2"] == team2)) |
                 ((df["Team 1"] == team2) & (df["Team 2"] == team1))]

    if matches.empty:
        return {
            "wins_team1": 0, "wins_team2": 0, "draws": 0,
            "win_rate_team1": 0, "win_rate_team2": 0,
            "goal_diff_team1": 0, "goal_diff_team2": 0
        }

    if lookback_years:
        cutoff = matches["Date"].max() - pd.DateOffset(years=lookback_years)
        matches = matches[matches["Date"] >= cutoff]

    wins_team1, wins_team2, draws = 0, 0, 0
    goals_team1, goals_team2 = 0, 0

    matches = matches.sort_values("Date", ascending=False).reset_index(drop=True)

    for idx, row in matches.iterrows():
        weight = decay ** idx  # newer matches weigh more
        ft = str(row["FT"]).replace("–", "-").strip()
        if "-" not in ft:
            continue
        score1, score2 = map(int, ft.split("-"))

        if row["Team 1"] == team1:
            goals_team1 += score1 * weight
            goals_team2 += score2 * weight
            if score1 > score2:
                wins_team1 += weight
            elif score1 < score2:
                wins_team2 += weight
            else:
                draws += weight
        else:
            goals_team1 += score2 * weight
            goals_team2 += score1 * weight
            if score2 > score1:
                wins_team1 += weight
            elif score2 < score1:
                wins_team2 += weight
            else:
                draws += weight

    total_games = wins_team1 + wins_team2 + draws
    win_rate_team1 = wins_team1 / total_games if total_games else 0
    win_rate_team2 = wins_team2 / total_games if total_games else 0

    return {
        "wins_team1": wins_team1,
        "wins_team2": wins_team2,
        "draws": draws,
        "win_rate_team1": win_rate_team1,
        "win_rate_team2": win_rate_team2,
        "goal_diff_team1": goals_team1 - goals_team2,
        "goal_diff_team2": goals_team2 - goals_team1
    }
