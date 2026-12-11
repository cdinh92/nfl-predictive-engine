# 🏈 NFL Predictive Engine

An end-to-end machine learning pipeline that forecasts NFL game margins, total points, win probabilities, and Against-the-Spread (ATS) edges using leak-free rolling efficiency metrics (`nflreadpy` play-by-play EPA, CPOE, and box-score differentials) paired with variance-calibrated XGBoost regressors.

---

## 📊 Latest Weekly Slate Projections (Week 13)

> *Auto-generated dark-slate summary table featuring pure-stats XGBoost score projections, win probabilities, and projected margins.*

![Week 13 NFL Simple Predictions](predictions/week_13/nfl_predictions_week_13_simple.png)

> 🎯 **Want full sportsbook lines & edge breakdowns?** View the [**Week 13 Detailed Matchup Cards (Spreads, Totals & Moneylines)**](predictions/week_13/nfl_predictions_week_13.png) for side-by-side BetMGM odds comparisons and model edge highlights.

---

## 📈 Prior Week Performance Recap (Week 12)

Across the 11 Sunday/Monday matchups evaluated in Week 12 (`Variance Scale: 1.38x`), the model posted a **6–5 (54.5%)** straight-up record, anchored by a **2–0 (100.0%)** sweep in the High Confidence tier and strong totals accuracy on close games.

* **Overall Straight-Up Record:** **6–5 (54.5%)**
* **High Confidence Picks:** **2–0 (100.0%)** — Bengals (`+10.2` proj. vs. `+10` actual) & Jaguars (`+9.9` proj. vs. `+17` actual)
* **Medium Confidence Picks:** **1–1 (50.0%)** — Commanders hit (`27–17`); Buccaneers upset at home by Panthers (`20–38`)
* **Low Confidence / Toss-Up Picks:** **3–4 (42.9%)** — Vikings, Patriots, and 49ers hit; 4 of 7 games decided by $\le 4$ points
* **Mean Absolute Margin Error (MAE):** **11.15 pts** | **Mean Absolute Total Error:** **8.61 pts** (4 games within 3.1 pts of projected total)

<details>
<summary><strong>📋 View Full Week 12 Game-by-Game Results Table</strong></summary>

<br>

| Tier | Matchup | Model Pick & Margin | Actual Score & Margin | Result | Proj. Total vs. Actual |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **High** | Saints @ Bengals | **Bengals +10.2** (26.0–15.8) | **Bengals 19–9** (+10) | **WIN** | 41.8 vs. 28 (-13.8) |
| **High** | Titans @ Jaguars | **Jaguars +9.9** (27.6–17.7) | **Jaguars 37–20** (+17) | **WIN** | 45.3 vs. 57 (+11.7) |
| **Medium** | Commanders @ Cardinals | **Commanders +2.1** (22.5–20.4) | **Commanders 27–17** (+10) | **WIN** | 42.9 vs. 44 (+1.1) |
| **Medium** | Panthers @ Buccaneers | **Buccaneers +9.3** (27.6–18.2) | **Panthers 38–20** (-18) | **LOSS** | 45.8 vs. 58 (+12.2) |
| **Low** | Ravens @ Texans | **Ravens +3.5** (24.7–21.2) | **Texans 26–23 OT** (-3) | **LOSS** | 45.9 vs. 49 (+3.1) |
| **Low** | Giants @ Colts | **Colts +2.5** (22.9–20.4) | **Giants 34–30** (-4) | **LOSS** | 43.4 vs. 64 (+20.6) |
| **Low** | Jets @ Dolphins | **Dolphins +7.7** (25.9–18.2) | **Jets 23–12** (-11) | **LOSS** | 44.0 vs. 35 (-9.0) |
| **Low** | Falcons @ Vikings | **Vikings +1.5** (22.6–21.1) | **Vikings 28–14** (+14) | **WIN** | 43.8 vs. 42 (-1.8) |
| **Low** | Patriots @ Chargers | **Patriots +1.3** (23.0–21.8) | **Patriots 35–10** (+25) | **WIN** | 44.8 vs. 45 (+0.2) |
| **Low** | Seahawks @ 49ers | **49ers +5.5** (23.6–18.1) | **49ers 20–17** (+3) | **WIN** | 41.7 vs. 37 (-4.7) |
| **Low** | Raiders @ Browns | **Browns +0.6** (21.9–21.2) | **Raiders 16–13** (-3) | **LOSS** | 43.1 vs. 29 (-14.1) |

*Archive Charts:* [Week 12 Simple Table](predictions/week_12/nfl_predictions_week_12_simple.png) | [Week 12 Detailed Cards](predictions/week_12/nfl_predictions_week_12.png)

</details>

---

## ⚙️ How the Pipeline Works

1. **Leak-Free Feature Engineering (`02_feature_engineering.py`)**
   * Computes rolling team offensive and defensive efficiency metrics (EPA/play, CPOE, net yards per play, passing/rushing differentials, and opponent-adjusted efficiency) strictly from prior games.
2. **Variance-Calibrated XGBoost Training (`03_model_training.py`)**
   * Trains separate XGBoost regressors for **point differential** and **total game points**.
   * Derives an out-of-sample **Variance Scale Factor** from walk-forward validation folds to eliminate regression-to-the-mean compression, stretching raw margin predictions onto the true NFL point-spread scale.
3. **Weekly Slate Inference & Market Comparison (`07_predict_weekly_slate.py`)**
   * Automatically skips games that have already kicked off at runtime so mid-week reruns only display upcoming matchups.
   * Generates pure-stats projected team scores (`away_projected_score` @ `home_projected_score`) and compares calibrated model lines against BetMGM spreads, totals, and moneylines to surface `ats_edge`, `total_edge`, and confidence tiers (`High`, `Moderate`, `Low`).
4. **Dual Dark-Slate Dashboard Export (`render_prediction_table.py`)**
   * Exports two dark-mode boards per week:
     * **Quick Picks Table (`nfl_predictions_week_<N>_simple.png`)**: Clean 9-column overview (`Match up`, `Date & Time`, `Model Blend`, `Vegas`, `Winner Pick`, `Margin`, `Home Score`, `Away Score`, `Total`).
     * **Detailed Matchup Cards (`nfl_predictions_week_<N>.png`)**: 2-column visual board with normalized NFL team logos, win-probability split bars, sportsbook odds tiles, and emerald model-edge highlights.

---

## 🚀 Quickstart & Usage

### 1. Environment Setup
```bash
git clone https://github.com/cdinh92/nfl-predictive-engine.git
cd nfl-predictive-engine
python -m venv env
source env/bin/activate
pip install -r requirements.txt
```

*(Optional)* Create a `.env` file in the project root if pulling live US market lines:
```env
ODDS_API_KEY=your_the_odds_api_key
```

### 2. Run the Weekly Prediction & Render Pipeline
```bash
# 1. Train & serialize the variance-calibrated margin model bundle
python src/03_model_training.py

# 2. Generate weekly JSON predictions & market edge comparisons
python src/07_predict_weekly_slate.py

# 3. Render both the simple summary table and detailed matchup cards
python src/render_prediction_table.py
```

---

## 📁 Repository Structure

```text
nfl-predictive-engine/
├── data/                                         # Engineered rolling feature datasets
├── models/                                       # Serialized XGBoost model bundles (.joblib)
├── predictions/
│   ├── week_12/                                  # Week 12 archive (JSON & PNG boards)
│   └── week_13/
│       ├── predictions_2026_week_13.json         # Weekly JSON payload & odds snapshot
│       ├── nfl_predictions_week_13_simple.png    # Clean 9-column summary table
│       └── nfl_predictions_week_13.png           # Detailed 2-column sportsbook card board
├── src/
│   ├── 02_feature_engineering.py
│   ├── 03_model_training.py
│   ├── 07_predict_weekly_slate.py
│   └── render_prediction_table.py
└── README.md
```

---

## ⚠️ Disclaimer

This project is built for statistical modeling, data visualization, and sports analytics research. Model projections are informational only and do not constitute financial or betting advice.