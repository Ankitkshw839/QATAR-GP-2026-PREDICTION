# 🏎️ 2026 Qatar Grand Prix — Top-6 Monte Carlo Race Winner Predictor

An end-to-end data collection, coupled multi-car Monte Carlo simulation, and interactive standalone HTML/CSS/JS telemetry dashboard predicting the winner of the **2026 Formula 1 Qatar Grand Prix** (Lusail International Circuit, 57 laps) among the **Top 6 Qualifying Drivers**.

---

## 🏆 Predicted Winner & Top-6 Monte Carlo Results (20,000 Simulations)

| Pred Rank | Driver | Team | Grid | Quali (Q3) | FP3 Best | FP2 Med Long Run | Win Prob | Podium Prob | Avg Pos |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **Kimi Antonelli (`ANT`)** | Mercedes | P2 | `1:21.823` | `1:22.400` | `88.445s` | **47.24%** | **86.4%** | **2.05** |
| **2** | **George Russell (`RUS`)** | Mercedes | P1 (Pole) | `1:21.695` | `1:22.649` | `88.728s` | **35.82%** | **80.2%** | **2.38** |
| **3** | **Lando Norris (`NOR`)** | McLaren | P3 | `1:22.175` | `1:23.268` | `89.253s` | **6.40%** | **44.2%** | **3.80** |
| **4** | **Max Verstappen (`VER`)** | Red Bull Racing | P6 | `1:22.332` | `1:22.910` | `88.910s` | **5.58%** | **39.0%** | **3.92** |
| **5** | **Isack Hadjar (`HAD`)** | Red Bull Racing | P5 | `1:22.291` | `1:23.087` | `89.186s` | **2.66%** | **26.6%** | **4.35** |
| **6** | **Oscar Piastri (`PIA`)** | McLaren | P4 | `1:22.245` | `1:23.289` | `89.526s` | **2.31%** | **23.6%** | **4.50** |

---

## 🔬 Modeling Architecture

1. **Live Telemetry Ingestion (`src/collect_data.py`)**
   - Pulls official **OpenF1 API** session data for Qatar 2026: **FP1 (`11421`), FP2 (`11422`), FP3 (`11423`), and Qualifying (`11424`)** including lap sectors, speed traps, weather, stints, and official starting grid.
   - Extracts representative **FP2 Medium evening long-run pace & degradation slopes**, cumulative practice tyre mileage, and 2026 season race pace/form.
2. **Coupled 6-Car 57-Lap Monte Carlo Simulator (`src/monte_carlo_winner.py`)**
   - Simulates all Top-6 qualifiers simultaneously across **20,000 races**:
     - **Turn 1 launch & grid spacing**
     - **Mandatory 27-lap maximum stint cap** & minimum 2-stop regulation (accounting for Mercedes/Red Bull saving 2 fresh C1 Hard sets vs McLaren scrubbing 1 Hard set in practice)
     - **Lusail dirty-air penalty** (`< 1.35s` gap) & speed-trap-weighted overtaking thresholds
     - **Safety Car (`72%`) & VSC (`22%`)** pack compression, opportunistic cheap pit stops, and teammate double-stack penalties
3. **Interactive HTML Telemetry Webpage (`index.html`)**
   - Standalone dark-mode F1 dashboard with zero external chart dependencies (`file://` and GitHub Pages compatible).
   - Includes **All / Safety Car / Clean Race** scenario filters, **P1–P6 Finish Position Probability Matrix**, **FP2 Long-Run Pace curves**, **Monte Carlo Convergence chart**, **Full 22-Driver Starting Grid**, and an **in-browser 2,000-race What-If simulator**.

---

## 🚀 Usage

Open `index.html` directly in any browser (or serve via GitHub Pages), or re-run the Python pipeline:

```bash
python src/run_all.py
```
