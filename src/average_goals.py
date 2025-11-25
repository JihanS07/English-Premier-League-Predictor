import pandas as pd
from collections import deque

def add_avg_goals(df, rolling_window=None):
    df = df.sort_values("Date").reset_index(drop=True).copy()

    df["AvgGoalsScored_Team1"] = None
    df["AvgGoalsConceded_Team1"] = None
    df["AvgGoalsScored_Team2"] = None
    df["AvgGoalsConceded_Team2"] = None

    if rolling_window:
        team_stats = {}  # each team stores deque of last N matches
    else:
        team_stats = {}  # cumulative stats

    for i, row in df.iterrows():
        team1, team2 = row["Team 1"], row["Team 2"]
        ft = str(row["FT"]).replace("–", "-").strip()
        if "-" not in ft:
            continue
        goals1, goals2 = map(int, ft.split("-"))

        def get_avg(team):
            if team not in team_stats:
                return 0, 0
            if rolling_window:
                matches = team_stats[team]
                if not matches:
                    return 0, 0
                gf = sum(m[0] for m in matches)
                ga = sum(m[1] for m in matches)
                return gf / len(matches), ga / len(matches)
            else:
                stats = team_stats[team]
                if stats["games"] == 0:
                    return 0, 0
                return (stats["goals_for"] / stats["games"],
                        stats["goals_against"] / stats["games"])

        avg1_for, avg1_against = get_avg(team1)
        avg2_for, avg2_against = get_avg(team2)

        df.at[i, "AvgGoalsScored_Team1"] = avg1_for
        df.at[i, "AvgGoalsConceded_Team1"] = avg1_against
        df.at[i, "AvgGoalsScored_Team2"] = avg2_for
        df.at[i, "AvgGoalsConceded_Team2"] = avg2_against

        if rolling_window:
            for team, gf, ga in [(team1, goals1, goals2), (team2, goals2, goals1)]:
                if team not in team_stats:
                    team_stats[team] = deque(maxlen=rolling_window)
                team_stats[team].append((gf, ga))
        else:
            for team, gf, ga in [(team1, goals1, goals2), (team2, goals2, goals1)]:
                if team not in team_stats:
                    team_stats[team] = {"games": 0, "goals_for": 0, "goals_against": 0}
                team_stats[team]["games"] += 1
                team_stats[team]["goals_for"] += gf
                team_stats[team]["goals_against"] += ga

    return df
