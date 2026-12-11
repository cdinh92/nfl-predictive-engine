# 🏈 NFL Predictive Engine

An end-to-end machine learning pipeline that forecasts NFL game margins, total points, win probabilities, and Against-the-Spread (ATS) edges using leak-free rolling efficiency metrics (`nflreadpy` play-by-play EPA, CPOE, and box-score differentials) paired with variance-calibrated XGBoost regressors.

---

## 📊 Latest Weekly Slate Projections (Week 14)

> *Auto-generated dark-slate summary table featuring pure-stats XGBoost score projections, win probabilities, and projected margins.*

![Week 14 NFL Simple Predictions](predictions/week_14/nfl_predictions_week_14_simple.png)

> 🎯 **Want full sportsbook lines & edge breakdowns?** View the [**Week 14 Detailed Matchup Cards (Spreads, Totals & Moneylines)**](predictions/week_14/nfl_predictions_week_14.png) for side-by-side BetMGM odds comparisons and model edge highlights.

---

## 📈 Prior Week Performance Recap (Week 13)

Across all 14 matchups evaluated in Week 13 (`Variance Scale: 1.38x`), the model posted a **5–9 (35.7%)** straight-up record, anchored by a **1–0 (100.0%)** hit in the High Confidence tier and strong margin precision on close games (`0.6` to `1.3` pts error on Steelers/Texans, Chargers/Buccaneers, and Eagles/Cardinals), though several blowout upsets and sub-55% coin-flip picks weighed on overall accuracy.

* **Overall Straight-Up Record:** **5–9 (35.7%)** (`4–2` on home picks, `2–6` on road picks)
* **High Confidence Picks:** **1–0 (100.0%)** — Buccaneers (`+6.7` proj. vs. `+8` actual, `20–12`)
* **Medium Confidence Picks:** **3–3 (50.0%)** — Packers (`33–20`), 49ers (`33–23`), and Broncos (`41–10`) hit; road favorites Bengals, Commanders, and Bills upset
* **Low Confidence / Toss-Up Picks:** **1–6 (14.3%)** — Vikings (`30–17`) hit; all five picks below `54.5%` model blend missed
* **Mean Absolute Margin Error (MAE):** **11.88 pts** | **Mean Absolute Total Error:** **10.76 pts** (Steelers vs. Texans within `0.6` pts of margin; 49ers vs. Giants within `12.4` pts on a 56-pt shootout)

<details>
<summary><strong>📋 View Full Week 13 Game-by-Game Results Table</strong></summary>

<br>

| Tier | Matchup | Model Pick & Margin | Actual Score & Margin | Result | Proj. Total vs. Actual |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **High** | Chargers @ Buccaneers | **Buccaneers +6.7** (24.1–17.5) | **Buccaneers 20–12** (+8) | **WIN** | 41.6 vs. 32 (-9.6) |
| **Medium** | Bengals @ Browns | **Bengals +4.9** (24.6–19.7) | **Browns 27–10** (-17) | **LOSS** | 44.3 vs. 37 (-7.3) |
| **Medium** | Packers @ Saints | **Packers +4.0** (23.5–19.5) | **Packers 33–20** (+13) | **WIN** | 43.0 vs. 53 (+10.0) |
| **Medium** | 49ers @ Giants | **49ers +3.2** (23.4–20.2) | **49ers 33–23** (+10) | **WIN** | 43.6 vs. 56 (+12.4) |
| **Medium** | Commanders @ Titans | **Commanders +3.8** (21.8–18.0) | **Titans 27–20** (-7) | **LOSS** | 39.9 vs. 47 (+7.1) |
| **Medium** | Dolphins @ Broncos | **Broncos +3.2** (21.5–18.3) | **Broncos 41–10** (+31) | **WIN** | 39.8 vs. 51 (+11.2) |
| **Medium** | Bills @ Patriots | **Bills +3.4** (26.2–22.8) | **Patriots 26–24** (-2) | **LOSS** | 49.0 vs. 50 (+1.0) |
| **Low** | Chiefs @ Rams | **Rams +1.7** (26.0–24.3) | **Chiefs 17–10** (-7) | **LOSS** | 50.4 vs. 27 (-23.4) |
| **Low** | Lions @ Falcons | **Falcons +3.2** (25.4–22.2) | **Lions 20–12** (-8) | **LOSS** | 47.6 vs. 32 (-15.6) |
| **Low** | Jaguars @ Bears | **Jaguars +2.3** (23.7–21.4) | **Bears 27–9** (-18) | **LOSS** | 45.1 vs. 36 (-9.1) |
| **Low** | Eagles @ Cardinals | **Eagles +0.3** (21.6–21.3) | **Cardinals 39–38** (-1) | **LOSS** | 42.9 vs. 77 (+34.1) |
| **Low** | Panthers @ Vikings | **Vikings +1.3** (23.8–22.5) | **Vikings 30–17** (+13) | **WIN** | 46.3 vs. 47 (+0.7) |
| **Low** | Texans @ Steelers | **Steelers +2.4** (25.7–23.3) | **Steelers 13–10** (+3) | **WIN** | 49.0 vs. 23 (-26.0) |
| **Low** | Cowboys @ Seahawks | **Cowboys +2.3** (23.6–21.3) | **Seahawks 36–10** (-26) | **LOSS** | 44.9 vs. 46 (+1.1) |

*Archive Charts:* [Week 13 Simple Table](predictions/week_13/nfl_predictions_week_13_simple.png) | [Week 13 Detailed Cards](predictions/week_13/nfl_predictions_week_13.png)

</details>

<details>
<summary><strong>🗂️ Prior Archive: Week 12 Performance Recap (6–5, 54.5%)</strong></summary>

<br>

Across the 11 Sunday/Monday matchups evaluated in Week 12 (`Variance Scale: 1.38x`), the model posted a **6–5 (54.5%)** straight-up record, anchored by a **2–0 (100.0%)** sweep in the High Confidence tier and strong totals accuracy on close games (**Mean Absolute Margin Error:** `11.15 pts` | **Mean Absolute Total Error:** `8.61 pts`).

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
│   ├── week_13/                                  # Week 13 archive (JSON & PNG boards)
│   └── week_14/
│       ├── predictions_2026_week_14.json         # Weekly JSON payload & odds snapshot
│       ├── nfl_predictions_week_14_simple.png    # Clean 9-column summary table
│       └── nfl_predictions_week_14.png           # Detailed 2-column sportsbook card board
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