# English Premier League Match Outcome Predictor

Predicts whether a Premier League match ends in a home win, draw or away win, using ten seasons of
match data (2010 to 2020). Every feature is built only from matches played before the one being
predicted.

## Results

Models are trained on the earliest 80% of matches and tested on the last 20%, which covers the
2018 to 2020 seasons. The split is by date, so the models never see the future.

| Model | Accuracy | AUC |
|---|---|---|
| Logistic regression | 55.1% | 0.67 |
| Random forest | 53.6% | 0.68 |
| Gradient boosting | 51.4% | 0.66 |
| Always pick the home team | 46.4% | 0.50 |

Logistic regression is the best model on accuracy and is the one saved to `model/model.pkl`.

An earlier version of this pipeline scored close to 100%. That number was wrong. The final score
of each match was being passed in as a feature, and the head-to-head feature counted the match
it was predicting. Both are fixed, and the numbers above are what the models really do.

## Features

There are 21 numeric features per match:

- Elo ratings for both teams, updated after every match
- Points per game over each team's last 5 matches, overall and split by home and away
- Average goals scored and conceded over the last 5 matches
- Head-to-head points per game between the two teams over the previous 5 years
- Days of rest since each team's last match
- Home and away indicators

Each feature type has its own module in `src/` (`elo.py`, `recent_form.py`, `average_goals.py`,
`head_to_head.py`, `rest.py`, `home_away.py`), and `features.py` puts them together.

## Running it

```
pip install -r requirements.txt
python src/train_pipeline.py
```

This loads `data/Book1_with_features.xlsx`, trains the three models, prints accuracy, a confusion
matrix and a classification report for each one, and saves the best model.

## Files

```
data/                 season CSVs and the combined feature file
src/train_pipeline.py training and evaluation
src/features.py       builds all features
src/train.ipynb       exploration and plots
model/model.pkl       saved model with its feature list and label encoder
```
