import pandas as pd
import matplotlib.pyplot as plt



ranked_teams_2010 = [
    "Chelsea FC",
    "Manchester United FC",
    "Arsenal FC",
    "Tottenham Hotspur FC",
    "Manchester City FC",
    "Aston Villa FC",
    "Liverpool FC",
    "Everton FC",
    "Birmingham City FC",
    "Blackburn Rovers FC",
    "Stoke City FC",
    "Fulham FC",
    "Sunderland FC",
    "Bolton Wanderers FC",
    "Wolverhampton Wanderers FC",
    "Wigan Athletic FC",
    "West Ham United FC",
    "Burnley FC",
    "Hull City FC",
    "Portsmouth FC"
]


def elo_from_table(ranked_teams): 
    elo = {}
    for i, team in enumerate(ranked_teams):
        elo[team] = 2000 - i * 10 
    return elo 


elo_dict = elo_from_table(ranked_teams_2010)

def update_elo(elo_dict, team1, team2, score1, score2, match_num, total_matches, base_k=20):
    # expected probabilities
    exp1 = 1 / (1 + 10 ** ((elo_dict[team2] - elo_dict[team1]) / 400))
    exp2 = 1 - exp1
    
    # results
    if score1 > score2:
        result1, result2 = 1, 0
    elif score1 < score2:
        result1, result2 = 0, 1
    else:
        result1, result2 = 0.5, 0.5

    # regression factor k
    progress = match_num / total_matches
    if progress < 0.25:   # pending half of season
        k = base_k * 2     
    elif progress > 0.75: # final run of season
        k = base_k * 0.5   
    else:
        k = base_k   # mid-season
    
    # Update Elo
    elo_dict[team1] += k * (result1 - exp1)
    elo_dict[team2] += k * (result2 - exp2)

    return elo_dict


def apply_elo(df, elo_dict, base_k=20, history=None, home_advantage=80, decay_rate=0.95, base_rating=1500):
    if history is None:
        history = {}

    df = df.sort_values("Date").reset_index(drop=True).copy()
    df["Elo_Team1"] = None
    df["Elo_Team2"] = None

    total_matches = len(df)
    current_season = None

    for i, row in df.iterrows():
        # promoted season 
        season = row["Date"].year if row["Date"].month >= 8 else row["Date"].year - 1
        if current_season is None:
            current_season = season
        elif season != current_season:
            for team in elo_dict:
                elo_dict[team] = (elo_dict[team] - base_rating) * decay_rate + base_rating
            current_season = season

        team1, team2 = row["Team 1"], row["Team 2"]
        ft = str(row["FT"]).replace("–", "-").strip()
        if "-" not in ft:
            continue
        score1, score2 = map(int, ft.split("-"))

        if team1 not in elo_dict:
            elo_dict[team1] = assign_initial_elo(team1, elo_dict, season, history)
        if team2 not in elo_dict:
            elo_dict[team2] = assign_initial_elo(team2, elo_dict, season, history)

        df.at[i, "Elo_Team1"] = elo_dict[team1]
        df.at[i, "Elo_Team2"] = elo_dict[team2]

        progress = (i + 1) / total_matches
        if progress < 0.25:
            k = base_k * 2
        elif progress > 0.75:
            k = base_k * 0.5
        else:
            k = base_k

        rating1 = elo_dict[team1]
        rating2 = elo_dict[team2]
        rating1_adj = rating1 + home_advantage
        exp1 = 1 / (1 + 10 ** ((rating2 - rating1_adj) / 400))
        exp2 = 1 - exp1

        if score1 > score2:
            result1, result2 = 1, 0
        elif score1 < score2:
            result1, result2 = 0, 1
        else:
            result1, result2 = 0.5, 0.5

        elo_dict[team1] = rating1 + k * (result1 - exp1)
        elo_dict[team2] = rating2 + k * (result2 - exp2)

    return df, elo_dict, history



    
    # elo decay_rate = 0.95
def decay_elo(elo_dict, decay_rate=0.95, base_rating=1500):
    
    for team in elo_dict:
        elo_dict[team] = (elo_dict[team] - base_rating) * decay_rate + base_rating
    return elo_dict



def update_elo_with_home(elo_dict, team1, team2, score1, score2, home_team=None, base_k=20, home_advantage=80):
  
    # home team elo
    rating1 = elo_dict[team1]
    rating2 = elo_dict[team2]

    if home_team == team1:
        rating1 += home_advantage
    elif home_team == team2:
        rating2 += home_advantage


    exp1 = 1 / (1 + 10 ** ((rating2 - rating1) / 400))
    exp2 = 1 - exp1

  
    if score1 > score2:
        result1, result2 = 1, 0
    elif score1 < score2:
        result1, result2 = 0, 1
    else:
        result1, result2 = 0.5, 0.5

    # Update Elo
    elo_dict[team1] += base_k * (result1 - exp1)
    elo_dict[team2] += base_k * (result2 - exp2)

    return elo_dict



def assign_initial_elo(team, elo_dict, season, history):
    if team in elo_dict:
        return elo_dict[team]

    all_elos = list(elo_dict.values())
    bottom10 = min(all_elos) - 50   # first-time promoted
    bottom5 = min(all_elos) - 100  # relegated and promoted again

    if team not in history: 
        elo_dict[team] = bottom10
        history[team] = [season]
    else: 
        elo_dict[team] = bottom5
        history[team].append(season)

    return elo_dict[team]


def plot_elo(df, teams):
    plt.figure(figsize=(12,6))
    for team in teams:
        team_matches = df[(df["Team 1"] == team) | (df["Team 2"] == team)]
        elo_values = []
        dates = []
        for i, row in team_matches.iterrows():
            if row["Team 1"] == team:
                elo_values.append(row["Elo_Team1"])
            else:
                elo_values.append(row["Elo_Team2"])
            dates.append(row["Date"])
        plt.plot(dates, elo_values, label=team)

    plt.legend()
    plt.title("Elo Rating Trajectories")
    plt.xlabel("Date")
    plt.ylabel("Elo Rating")
    plt.show()




