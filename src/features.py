import pandas as pd
from elo import elo_from_table, apply_elo, ranked_teams_2010
from home_away import add_home_away_feature
from head_to_head import head_to_head
from average_goals import add_avg_goals
from recent_form import add_recent_form, add_h2h_points
from rest import add_days_rest

def build_features(df, elo_start=True, avg_goals=True, recent_form=True, h2h=True, rest=True, home_away=True):
    df = df.sort_values("Date").reset_index(drop=True).copy()

    # elo
    if elo_start:
        elo_dict = elo_from_table(ranked_teams_2010)
        df, elo_dict, history = apply_elo(df, elo_dict, base_k=20)

    # home away
    if home_away:
        df = add_home_away_feature(df)

    # average goals
    if avg_goals:
        df = add_avg_goals(df, rolling_window=5)  # last 5 matches rolling

    # recent form 
    if recent_form:
        df = add_recent_form(df, window=5, decay=0.9)

    # head to head ppg
    if h2h:
        df = add_h2h_points(df, lookback_years=5, decay=0.9)

    # rest
    if rest:
        df = add_days_rest(df)

    return df
