# Predicting Online Chess Game Outcomes

An end-to-end supervised machine learning project predicting the winner of online chess games before the middle game begins, using player ratings, opening theory depth, and game mode.

![Win Probability by Rating Difference](chess_win_probability.png)

## Project Overview

### 1. Question
Can we predict which player will win an online chess game before the middle game begins, using only the players' skill ratings, game mode (rated vs. casual), and opening theory length?

### 2. Data
The dataset originates from Lichess (an open-source chess platform) and initially contains 20,058 games across 16 variables. After removing 945 duplicate game IDs and filtering out 888 drawn games to focus on decisive outcomes, the final dataset consists of **18,225 unique games** (rows) and **4 pre-game predictive features** (variables):
* `rating_diff`: White rating minus Black rating (Elo points)
* `avg_rating`: Average Elo rating of both players
* `opening_ply`: Number of half-moves in the opening phase
* `rated_num`: Binary indicator of whether the match was rated (`1`) or casual (`0`)

Each row represents a single completed chess game, with the binary target `white_wins` (`1` = White won, `0` = Black won).

### 3. Method
Two classification models were trained and evaluated on a stratified 80/20 train-test split:
* **Logistic Regression** (primary interpretable baseline): Estimates calibrated win probabilities and quantifies how each rating point shifts the odds of winning.
* **Random Forest Classifier** (non-linear benchmark): Evaluates whether tree-based feature interactions improve predictive accuracy.

Feature standardization (`StandardScaler`) was fit strictly on the training split to prevent data leakage, and post-game variables (such as total turns or victory status) were excluded.

### 4. Main Result
Logistic Regression outperformed the Random Forest benchmark on unseen test games:

| Model | Test Accuracy | ROC-AUC |
| :--- | :---: | :---: |
| **Logistic Regression** | **65.3%** | **0.718** |
| Random Forest Classifier | 64.4% | 0.716 |

* **First-move advantage:** At equal ratings (`rating_diff = 0`), White wins **52.1%** of decisive games.
* **Impact of skill gap:** Every **+100 Elo** advantage increases White's win probability to **61.6%**, and **+200 Elo** raises it to **70.2%**.

### 5. What I Learned
A simple, well-calibrated linear model can outperform more complex tree ensembles when the underlying relationship is smooth and monotonic. Additionally, deduplicating records and excluding post-game features are essential to prevent target leakage and produce realistic predictions.

---

## Repository Structure
* `Chess_Outcome_ML.ipynb` — Complete Jupyter Notebook with data cleaning, feature engineering, model comparison, and visualization.
* `chess_win_probability.png` — Predicted vs. empirical win probability curve across Elo rating differences.
* `requirements.txt` — Python dependencies required to reproduce the analysis.

## How to Run
1. Clone the repository:
   ```bash
   git clone https://github.com/Dizzaris
cd chess-outcome-prediction
   cd chess-outcome-prediction
