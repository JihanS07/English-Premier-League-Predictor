# English Premier League Match Outcome Predictor

## Overview
This project builds a complete machine learning pipeline for predicting Premier League match outcomes using historical match data. It includes automated feature engineering, Elo based rating systems, data validation, and model training with probabilistic outputs for win, draw, and loss. All components are modular and designed for reproducibility, scalability, and performance evaluation.

---

## Features

- **Automated Feature Engineering**  
  Generates more than 15 predictive features, including Elo ratings, recent form, rest days, home and away strength, head to head performance, goal averages, and rolling match trends.

- **Modular Architecture**  
  Each feature type is implemented as its own Python module (`elo.py`, `recent_form.py`, `head_to_head.py`, `home_away.py`, `average_goals.py`, `rest.py`, `features.py`) for clarity and reusability.

- **Data Quality Detection**  
  Identifies and isolates mislabeled or uncategorized matches that would corrupt Elo updates or skew model performance.

- **Visualization Tools**  
  Includes Elo trend graphs, feature distribution plots, and debugging visualizations to validate model behavior.

- **Machine Learning Models**  
  Trains models such as logistic regression, random forest, and gradient boosting using scikit learn and produces calibrated probability predictions for all match outcomes.

- **End to End Pipeline**  
  Automated ingestion → preprocessing → feature generation → model training → evaluation.

---

## Project Structure

```text
project root/
│
├── data/
│   └── Book1_with_features.xlsx
│
├── src/
│   ├── elo.py
│   ├── recent_form.py
│   ├── head_to_head.py
│   ├── home_away.py
│   ├── average_goals.py
│   ├── rest.py
│   ├── features.py
│   ├── train.ipynb
│   └── train_pipeline.py
│
├── graphs/
│   └── elo_visualizations.png   # examples
│
├── models/
│   └── trained_models.pkl       # optional
│
├── requirements.txt
└── README.md
