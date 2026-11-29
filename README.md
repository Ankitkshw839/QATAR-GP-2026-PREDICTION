# 2026 Qatar Grand Prix — Top-6 Monte Carlo Race Winner Predictor

An end-to-end telemetry ingestion pipeline, vectorized coupled 6-car **2,000,000-race Monte Carlo simulator**, and minimalistic F1 pit-wall dashboard for the **2026 Formula 1 Qatar Grand Prix** at **Lusail International Circuit** (5.419 km, 16 turns, 57 laps).

---

## Dashboard Preview

### 1. Minimalistic F1 Pit Wall & Real Lusail GPS Simulation
![F1 Pit Wall Dashboard](<src/img/Screenshot 2026-11-29 193231.png>)

### 2. Live Lusail Circuit Map & Corner Overtake Battle Inspector
![Live Lusail Simulation](<src/img/Screenshot 2026-11-29 193242.png>)

### 3. Speed Traps, Mini-Sectors & Finish Position Probability Matrix
![Telemetry & Probability Matrix](<src/img/Screenshot 2026-11-29 193257.png>)

### 4. Monte Carlo Win Probabilities Summary
![Win Probabilities](<src/img/Screenshot 2026-11-29 193029.png>)

---

## Predicted Winner & Top-6 Monte Carlo Results (2,000,000 Simulations)

- **Predicted Winner:** **Kimi Antonelli (`ANT`, Mercedes)** — **46.35%** Win Probability (±0.035% SE)
- **Simulation Runtime:** **271.24s** (684M coupled car-laps)
- **Safety Car Prior:** `72%` (`VSC 22%`) · **Median Winning Margin:** `6.90s`
- **Top-6 Simulated On-Track Overtakes:** **3.33 passes/race** across `84.45` close-following battle laps (`gap < 1.35s`)

| Pred Rank | Driver | Team | Grid | Quali (Q3) | FP3 Best | FP2 Med Long Run | ST Trap | Win Prob | Podium Prob | Avg Pos |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **Kimi Antonelli (`ANT`)** | Mercedes | P2 | `1:21.823` | `1:22.400` | `88.445s` | `321 km/h` | **46.35%** | **85.2%** | **2.09** |
| **2** | **George Russell (`RUS`)** | Mercedes | P1 (Pole) | `1:21.695` | `1:22.649` | `88.728s` | `320 km/h` | **37.36%** | **79.1%** | **2.39** |
| **3** | **Lando Norris (`NOR`)** | McLaren | P3 | `1:22.175` | `1:23.268` | `89.253s` | `324 km/h` | **6.04%** | **44.4%** | **3.79** |
| **4** | **Max Verstappen (`VER`)** | Red Bull Racing | P6 | `1:22.332` | `1:22.910` | `88.910s` | `319 km/h` | **5.70%** | **41.9%** | **3.84** |
| **5** | **Isack Hadjar (`HAD`)** | Red Bull Racing | P5 | `1:22.291` | `1:23.087` | `89.186s` | `319 km/h` | **2.65%** | **27.9%** | **4.31** |
| **6** | **Oscar Piastri (`PIA`)** | McLaren | P4 | `1:22.245` | `1:23.289` | `89.526s` | `323 km/h` | **1.90%** | **21.4%** | **4.58** |

---

## Lusail 4-Zone Corner Overtake Breakdown (2,000,000 Races)

| Corner Zone | Entry → Apex | DRS | Attempts / Race | Passes / Race | Lap Success % | Share of Passes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **T1 — Main Straight Hairpin** | `327 → 165 km/h` | YES | `46.28` | `2.521` | `5.4%` | **75.6%** |
| **T16 — Final Exit Switchback** | `280 → 162 km/h` | YES | `13.51` | `0.389` | `2.9%` | **11.7%** |
| **T6 — Slow Left Hairpin** | `234 → 97 km/h` | NO | `16.31` | `0.330` | `2.0%` | **9.9%** |
| **T10 — Infield Left Hairpin** | `252 → 147 km/h` | NO | `8.36` | `0.095` | `1.1%` | **2.9%** |

---

## Architecture

1. **OpenF1 Telemetry & Circuit Geometry Extraction ([collect_data.py](src/collect_data.py))**
   - Ingests Qatar 2026 **FP1 (`11421`), FP2 (`11422`), FP3 (`11423`), and Qualifying (`11424`)** laps, stints, weather, starting grid, and high-frequency `location` / `car_data` telemetry.
   - Extracts the 240-point closed GPS spline of **Lusail International Circuit**, infield pit lane, exact Sector 1/2/3 splits, DRS main straight zone, **Speed Traps (`ST`, `I1`, `I2`)**, Q3 corner apex speeds (`T1`, `T6`, `T7`, `T10`, `T12`, `T16`), and 25–26 FIA mini-sectors.
2. **Vectorized Coupled Monte Carlo Simulator ([monte_carlo_winner.py](src/monte_carlo_winner.py))**
   - Models the mandatory **27-lap maximum stint cap** & minimum 2-stop race rule, FP2 evening Medium degradation slopes, fresh C1 Hard allocations (`Mercedes`/`Red Bull` 2 fresh vs `McLaren` 1 fresh), `72%` Safety Car / `22%` VSC probabilities, and corner-specific overtaking at `T1`, `T6`, `T10`, and `T16`.
3. **Standalone F1 Pit Wall UI ([index.html](index.html))**
   - Pure black `#000000` + F1 timing yellow `#ffd600` interface with real animated Lusail GPS map (`SECTORS`, `SPEED`, `OVERTAKES` overlays), live corner battle ticker, Speed Trap & Mini-Sector comparisons, interactive Corner Battle Inspector, P1–P6 Finish Matrix, Turn 1 Pass Matrix, and full 22-car grid.

---

## Run Locally

```bash
python src/run_all.py
python -m http.server 8000
```
