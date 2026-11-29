"""Coupled 6-car 57-lap Monte Carlo race winner simulator for the 2026 Qatar GP."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
SUMMARY_PATH = ROOT_DIR / "data" / "top6_telemetry_summary.json"
SIM_RESULTS_PATH = ROOT_DIR / "data" / "qatar_2026_simulation_results.json"
RESULTS_DIR = ROOT_DIR / "results"

COMPOUND_OFFSET = {"SOFT": -0.35, "MEDIUM": 0.00, "HARD": 0.26}
COMPOUND_DEG = {
    # (linear_s_per_lap, quad_coeff, cliff_age) calibrated for Lusail 2026 C1/C2/C3
    "HARD": (0.046, 0.0012, 24.0),
    "MEDIUM": (0.078, 0.0028, 17.0),
    "SOFT": (0.145, 0.0085, 10.0),
}


@dataclass
class DriverModel:
    code: str
    full_name: str
    team: str
    team_colour: str
    grid_pos: int
    quali_s: float
    fp3_s: float
    fp2_lr_s: float
    season_rel_s: float
    base_race_pace_s: float
    pace_std_s: float
    tyre_mgmt_factor: float
    speed_bonus_s: float
    dnf_prob: float
    strategy_options: list[tuple[tuple[str, str, str], tuple[int, int]]]


def build_driver_models(summary: dict[str, Any]) -> list[DriverModel]:
    """Calibrate driver simulation parameters from OpenF1 FP1-FP3, Quali, and 2026 season telemetry."""
    raw = summary["top6_drivers"]
    min_lr = min(d["practice"]["fp2_long_run_median_s"] for d in raw)
    min_season = min(d["season_2026"].get("season_rel_pace_s", 0.0) for d in raw)
    min_quali = min(d["quali"]["q3_s"] for d in raw)
    min_fp3 = min(d["practice"]["fp3_best_s"] for d in raw)

    # Lusail baseline clean-air fuel-corrected lap anchor (s)
    lusail_anchor = 83.25
    models: list[DriverModel] = []

    for d in raw:
        code = d["code"]
        lr_delta = d["practice"]["fp2_long_run_median_s"] - min_lr
        sea_delta = d["season_2026"].get("season_rel_pace_s", 0.0) - min_season
        q_delta = d["quali"]["q3_s"] - min_quali
        fp3_delta = d["practice"]["fp3_best_s"] - min_fp3

        # Synthesized race pace delta (weights: 30% FP2 long run, 25% 2026 season pace, 35% Quali, 10% FP3)
        # Shrink raw practice/season gap by 0.72 to account for unknown FP2 fuel-load offsets
        raw_delta = 0.30 * lr_delta + 0.25 * sea_delta + 0.35 * q_delta + 0.10 * fp3_delta
        rel_race_delta = 0.72 * raw_delta

        # Tyre management multiplier derived from FP2 degradation slope (bounded 0.90 - 1.12)
        slope = float(d["practice"]["fp2_long_run_deg_slope_s_per_lap"])
        tyre_mgmt = float(np.clip(0.93 + 0.50 * max(slope, 0.0), 0.90, 1.12))

        # Top speed overtake edge (324 km/h McLaren vs 319 km/h Red Bull)
        vmax = float(d["quali"]["max_speed_kmh"])
        speed_bonus = float(np.clip((vmax - 321.0) * 0.03, -0.10, 0.12))

        # Conservative race DNF risk (shrink 2026 empirical rate toward 4.5% prior)
        emp_dnf = float(d["season_2026"].get("dnf_rate", 0.05))
        dnf_prob = float(np.clip(0.30 * emp_dnf + 0.70 * 0.045, 0.030, 0.070))

        # Pace consistency (lower std = cleaner execution)
        pace_std = 0.25 if code in ("ANT", "VER", "RUS") else 0.28

        # Valid 2-stop strategies respecting 27-lap cap and actual fresh Hard availability
        if d["fresh_hard_sets_remaining"] >= 2:
            strat_opts = [
                (("MEDIUM", "HARD", "HARD"), (17, 37)),
                (("HARD", "MEDIUM", "HARD"), (19, 37)),
                (("HARD", "HARD", "MEDIUM"), (19, 39)),
            ]
        else:
            # McLaren used 1 Hard set in practice -> rely on 1 fresh Hard + 2 Mediums
            strat_opts = [
                (("MEDIUM", "HARD", "MEDIUM"), (17, 40)),
                (("HARD", "MEDIUM", "MEDIUM"), (21, 39)),
                (("MEDIUM", "MEDIUM", "HARD"), (17, 35)),
            ]

        models.append(
            DriverModel(
                code=code,
                full_name=d["full_name"],
                team=d["team"],
                team_colour=d["team_colour"],
                grid_pos=int(d["grid_pos"]),
                quali_s=float(d["quali"]["q3_s"]),
                fp3_s=float(d["practice"]["fp3_best_s"]),
                fp2_lr_s=float(d["practice"]["fp2_long_run_median_s"]),
                season_rel_s=float(d["season_2026"].get("season_rel_pace_s", 0.0)),
                base_race_pace_s=round(lusail_anchor + rel_race_delta, 4),
                pace_std_s=pace_std,
                tyre_mgmt_factor=round(tyre_mgmt, 3),
                speed_bonus_s=round(speed_bonus, 3),
                dnf_prob=round(dnf_prob, 4),
                strategy_options=strat_opts,
            )
        )
    return sorted(models, key=lambda m: m.grid_pos)


def _deg_penalty(comp: str, age: int, temp_factor: float, mgmt_factor: float) -> float:
    lin, quad, cliff = COMPOUND_DEG[comp]
    excess = max(0.0, float(age) - cliff)
    return temp_factor * mgmt_factor * (lin * age + quad * (excess ** 2))


def run_coupled_monte_carlo(
    models: list[DriverModel],
    n_sims: int = 20000,
    seed: int = 20261129,
    sc_prob: float = 0.72,
    vsc_prob: float = 0.22,
    track_temp_mean: float = 27.0,
) -> dict[str, Any]:
    """Run coupled 6-car 57-lap Monte Carlo simulation and return full probabilities & convergence."""
    rng = np.random.default_rng(seed)
    n_drv = len(models)
    total_laps = 57
    max_stint = 27

    wins = np.zeros(n_drv, dtype=int)
    podiums = np.zeros(n_drv, dtype=int)
    dnfs = np.zeros(n_drv, dtype=int)
    pos_counts = np.zeros((n_drv, n_drv), dtype=int)
    finish_times_sum = np.zeros(n_drv, dtype=float)
    finish_counts = np.zeros(n_drv, dtype=int)

    # Track scenarios (SC vs Clean) and convergence checkpoints
    sc_wins = np.zeros(n_drv, dtype=int)
    clean_wins = np.zeros(n_drv, dtype=int)
    sc_races = 0
    clean_races = 0

    convergence_checkpoints = [500, 1000, 2500, 5000, 10000, 15000, n_sims]
    convergence_history = []

    sample_race_gaps: list[dict[str, Any]] = []
    win_margins_s: list[float] = []
    strategy_win_counts: dict[str, int] = {}

    # Pre-sample arrays for speed
    green_pit_mean = 26.99
    sc_pit_mean = 12.95
    vsc_pit_mean = 17.54

    for sim in range(1, n_sims + 1):
        # Weather & track temp for this race
        track_temp = float(rng.normal(track_temp_mean, 1.6))
        temp_factor = float(np.clip(1.0 + 0.012 * (track_temp - 28.0), 0.86, 1.30))

        # Safety Car / VSC occurrence
        sc_laps = np.zeros(total_laps + 1, dtype=bool)
        vsc_laps = np.zeros(total_laps + 1, dtype=bool)
        u_sc = rng.random()
        has_sc = False
        if u_sc < sc_prob:
            has_sc = True
            sc_races += 1
            s_lap = int(rng.integers(3, 50))
            dur = int(rng.integers(3, 6))
            sc_laps[s_lap : min(total_laps + 1, s_lap + dur)] = True
            # ~35% chance of a second late SC at Lusail
            if rng.random() < 0.30 and s_lap < 35:
                s2 = int(rng.integers(s_lap + 8, 52))
                sc_laps[s2 : min(total_laps + 1, s2 + int(rng.integers(3, 5)))] = True
        else:
            clean_races += 1
            if rng.random() < vsc_prob:
                v_lap = int(rng.integers(5, 52))
                vsc_laps[v_lap : min(total_laps + 1, v_lap + int(rng.integers(2, 4)))] = True

        # Driver race-day form jitter (reflects unknown race setup/fuel-load uncertainty)
        race_jitter = rng.normal(0.0, 0.25, size=n_drv)
        dnf_lap = np.full(n_drv, 999, dtype=int)
        for i, m in enumerate(models):
            if rng.random() < m.dnf_prob:
                dnf_lap[i] = int(rng.integers(1, total_laps + 1))

        # Assign strategy + ±2 lap pit window variation (always obeying <=27 stint cap)
        plans = []
        plan_labels = []
        for i, m in enumerate(models):
            idx = int(rng.integers(0, len(m.strategy_options)))
            comps, (p1_base, p2_base) = m.strategy_options[idx]
            p1 = int(np.clip(p1_base + rng.integers(-2, 3), 12, 26))
            p2 = int(np.clip(p2_base + rng.integers(-2, 3), p1 + 12, min(p1 + 27, 50)))
            if total_laps - p2 > max_stint:
                p2 = total_laps - max_stint
            plans.append((list(comps), [p1, p2]))
            plan_labels.append(f"{comps[0][0]}->{comps[1][0]}->{comps[2][0]} @L{p1},{p2}")

        # Initialize race state at Lap 0 -> Lap 1 Turn 1
        cum_time = np.array([(m.grid_pos - 1) * 0.34 for m in models], dtype=float)
        # Turn 1 launch variance (stronger for P2/P3/P6 aggression)
        launch_delta = rng.normal(0.0, 0.42, size=n_drv)
        cum_time += launch_delta

        stint_idx = np.zeros(n_drv, dtype=int)
        tyre_age = np.zeros(n_drv, dtype=int)
        stops_done = np.zeros(n_drv, dtype=int)
        alive = np.ones(n_drv, dtype=bool)
        pitted_this_lap = np.zeros(n_drv, dtype=bool)

        for lap in range(1, total_laps + 1):
            pitted_this_lap[:] = False
            is_sc = bool(sc_laps[lap])
            is_vsc = bool(vsc_laps[lap])

            # Check DNF
            for i in range(n_drv):
                if alive[i] and lap >= dnf_lap[i]:
                    alive[i] = False

            # Current track order among alive drivers before this lap
            alive_idx = [i for i in range(n_drv) if alive[i]]
            order = sorted(alive_idx, key=lambda idx: cum_time[idx])
            gap_ahead = {}
            car_ahead = {}
            for rank, idx in enumerate(order):
                if rank == 0:
                    gap_ahead[idx] = 999.0
                    car_ahead[idx] = None
                else:
                    prev = order[rank - 1]
                    gap_ahead[idx] = cum_time[idx] - cum_time[prev]
                    car_ahead[idx] = prev

            # Decide pit stops on this lap (planned OR opportunistic SC/VSC within 5 laps of window)
            team_pit_counts: dict[str, int] = {}
            for i in order:
                if stops_done[i] >= 2:
                    # Safety cap check
                    if tyre_age[i] >= max_stint:
                        pass
                    else:
                        continue
                planned_laps = plans[i][1]
                next_plan = planned_laps[stops_done[i]] if stops_done[i] < 2 else 999
                must_pit_cap = tyre_age[i] >= max_stint - 1
                planned_hit = lap >= next_plan
                opportunistic_sc = (is_sc or is_vsc) and (next_plan - lap <= 5) and (lap >= 10) and (total_laps - lap <= (2 - stops_done[i]) * max_stint)

                if must_pit_cap or planned_hit or opportunistic_sc:
                    pitted_this_lap[i] = True
                    stops_done[i] += 1
                    stint_idx[i] = min(stint_idx[i] + 1, 2)
                    tyre_age[i] = 0
                    tname = models[i].team
                    team_pit_counts[tname] = team_pit_counts.get(tname, 0) + 1

            # Simulate lap time for each alive driver
            fuel_pen = 0.055 * (total_laps - lap)
            new_times = cum_time.copy()
            for rank, i in enumerate(order):
                m = models[i]
                comp = plans[i][0][stint_idx[i]]
                deg_s = _deg_penalty(comp, int(tyre_age[i]), temp_factor, m.tyre_mgmt_factor)
                lap_noise = float(rng.normal(0.0, m.pace_std_s))
                base_lap = (
                    m.base_race_pace_s
                    + race_jitter[i]
                    + COMPOUND_OFFSET[comp]
                    + deg_s
                    + fuel_pen
                    + (3.8 if lap == 1 else 0.0)
                )

                if is_sc:
                    lap_t = base_lap * 1.38
                elif is_vsc:
                    lap_t = base_lap * 1.24 + 0.5 * lap_noise
                else:
                    lap_t = base_lap + lap_noise
                    # Coupled dirty air & overtaking logic at Lusail
                    ahead_idx = car_ahead[i]
                    if ahead_idx is not None and not pitted_this_lap[ahead_idx] and not pitted_this_lap[i]:
                        if gap_ahead[i] < 1.35:
                            # Dirty air drag/aero loss
                            lap_t += 0.28
                            proposed_time = cum_time[i] + lap_t
                            ahead_proposed = new_times[ahead_idx]
                            # Overtake requires overcoming Lusail difficulty (~0.52s margin - speed bonus)
                            margin_needed = 0.50 - m.speed_bonus_s
                            if proposed_time < ahead_proposed - margin_needed:
                                # Overtake succeeds (slight battle time loss)
                                lap_t += 0.25
                            elif proposed_time < ahead_proposed + 0.35:
                                # Held up behind car ahead
                                lap_t = max(lap_t, (ahead_proposed + 0.36) - cum_time[i])

                # Pit stop loss
                if pitted_this_lap[i]:
                    if is_sc:
                        pit_loss = float(rng.normal(sc_pit_mean, 0.75))
                    elif is_vsc:
                        pit_loss = float(rng.normal(vsc_pit_mean, 0.85))
                    else:
                        pit_loss = float(rng.normal(green_pit_mean, 0.95))
                    # Double stack delay if teammate also pitted same lap
                    if team_pit_counts.get(m.team, 0) > 1 and rank > 0:
                        pit_loss += float(rng.uniform(1.8, 3.2))
                    lap_t += max(9.5, pit_loss)

                new_times[i] = cum_time[i] + lap_t
                tyre_age[i] += 1

            # Under SC, pack gaps compress toward ~0.6s spacing
            if is_sc and lap < total_laps:
                sc_order = sorted([i for i in range(n_drv) if alive[i]], key=lambda idx: new_times[idx])
                if sc_order:
                    lead_t = new_times[sc_order[0]]
                    for r_idx, drv_i in enumerate(sc_order):
                        target_t = lead_t + r_idx * 0.65
                        if new_times[drv_i] > target_t:
                            new_times[drv_i] = 0.35 * new_times[drv_i] + 0.65 * target_t

            cum_time = new_times

        # Final race classification
        alive_final = sorted([i for i in range(n_drv) if alive[i]], key=lambda idx: cum_time[idx])
        dnf_final = sorted([i for i in range(n_drv) if not alive[i]], key=lambda idx: -dnf_lap[idx])
        final_order = alive_final + dnf_final

        for finish_pos, drv_i in enumerate(final_order):
            pos_counts[drv_i, finish_pos] += 1
            if not alive[drv_i]:
                dnfs[drv_i] += 1
            else:
                finish_times_sum[drv_i] += cum_time[drv_i]
                finish_counts[drv_i] += 1
            if finish_pos == 0 and alive[drv_i]:
                wins[drv_i] += 1
                if has_sc:
                    sc_wins[drv_i] += 1
                else:
                    clean_wins[drv_i] += 1
                s_key = plan_labels[drv_i].split(" @")[0]
                strategy_win_counts[s_key] = strategy_win_counts.get(s_key, 0) + 1
            if finish_pos < 3 and alive[drv_i]:
                podiums[drv_i] += 1

        if len(alive_final) >= 2:
            win_margins_s.append(float(cum_time[alive_final[1]] - cum_time[alive_final[0]]))

        if sim == 1 or sim in convergence_checkpoints:
            if sim in convergence_checkpoints:
                probs = {models[i].code: round(100.0 * wins[i] / sim, 2) for i in range(n_drv)}
                convergence_history.append({"n_sims": sim, "win_probs": probs})

        if sim <= 5:
            lead_t = cum_time[final_order[0]]
            sample_race_gaps.append({
                "sim_id": sim,
                "safety_car": has_sc,
                "winner": models[final_order[0]].code,
                "order": [
                    {
                        "pos": p + 1,
                        "code": models[idx].code,
                        "gap_s": round(float(cum_time[idx] - lead_t), 2) if alive[idx] else "DNF",
                        "strategy": plan_labels[idx],
                    }
                    for p, idx in enumerate(final_order)
                ],
            })

    # Compile driver prediction summary
    predictions = []
    for i, m in enumerate(models):
        win_p = 100.0 * wins[i] / n_sims
        pod_p = 100.0 * podiums[i] / n_sims
        dnf_p = 100.0 * dnfs[i] / n_sims
        avg_fin = sum((p + 1) * pos_counts[i, p] for p in range(n_drv)) / n_sims
        avg_time_min = (finish_times_sum[i] / max(finish_counts[i], 1)) / 60.0
        sc_win_p = 100.0 * sc_wins[i] / max(sc_races, 1)
        clean_win_p = 100.0 * clean_wins[i] / max(clean_races, 1)
        se_pct = 100.0 * np.sqrt((wins[i] / n_sims) * (1.0 - wins[i] / n_sims) / n_sims)

        predictions.append({
            "code": m.code,
            "full_name": m.full_name,
            "team": m.team,
            "team_colour": m.team_colour,
            "grid_pos": m.grid_pos,
            "quali_s": m.quali_s,
            "fp3_s": m.fp3_s,
            "fp2_lr_s": m.fp2_lr_s,
            "base_race_pace_s": round(m.base_race_pace_s, 3),
            "win_prob_pct": round(win_p, 2),
            "win_prob_se_pct": round(float(se_pct), 2),
            "podium_prob_pct": round(pod_p, 2),
            "dnf_prob_pct": round(dnf_p, 2),
            "expected_finish_pos": round(avg_fin, 2),
            "expected_race_time_min": round(avg_time_min, 2),
            "win_prob_sc_race_pct": round(sc_win_p, 2),
            "win_prob_clean_race_pct": round(clean_win_p, 2),
            "position_distribution_pct": [round(100.0 * pos_counts[i, p] / n_sims, 2) for p in range(n_drv)],
            "primary_strategy": f"{m.strategy_options[0][0][0]}->{m.strategy_options[0][0][1]}->{m.strategy_options[0][0][2]} @ L{m.strategy_options[0][1][0]},{m.strategy_options[0][1][1]}",
        })

    predictions_sorted = sorted(predictions, key=lambda x: x["win_prob_pct"], reverse=True)

    return {
        "meta": {
            "n_sims": n_sims,
            "seed": seed,
            "total_laps": total_laps,
            "max_stint_cap": max_stint,
            "sc_prob": sc_prob,
            "vsc_prob": vsc_prob,
            "sc_races_simulated": sc_races,
            "clean_races_simulated": clean_races,
            "median_win_margin_s": round(float(np.median(win_margins_s)), 2) if win_margins_s else 0.0,
            "mean_win_margin_s": round(float(np.mean(win_margins_s)), 2) if win_margins_s else 0.0,
        },
        "predicted_winner": predictions_sorted[0]["code"],
        "predictions": predictions_sorted,
        "strategy_win_share_pct": {
            k: round(100.0 * v / max(sum(strategy_win_counts.values()), 1), 2)
            for k, v in sorted(strategy_win_counts.items(), key=lambda x: -x[1])
        },
        "convergence": convergence_history,
        "sample_races": sample_race_gaps,
    }


def save_outputs(summary: dict[str, Any], sim_out: dict[str, Any]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    combined = {
        "event": summary["event"],
        "weather_by_session": summary["weather_by_session"],
        "telemetry": summary["top6_drivers"],
        "simulation": sim_out,
    }
    SIM_RESULTS_PATH.write_text(json.dumps(combined, indent=2), encoding="utf-8")

    df = pd.DataFrame(sim_out["predictions"])
    df.to_csv(RESULTS_DIR / "winner_predictions.csv", index=False)

    # Markdown report
    top = sim_out["predictions"][0]
    lines = [
        "# 2026 Qatar Grand Prix — Top-6 Monte Carlo Winner Prediction",
        "",
        f"**Predicted Race Winner:** **{top['full_name']} ({top['code']}, {top['team']})** — **{top['win_prob_pct']:.2f}%** Win Probability (±{top['win_prob_se_pct']:.2f}% SE)",
        f"- **Simulations Run:** {sim_out['meta']['n_sims']:,} coupled 57-lap races",
        f"- **Safety Car Prior:** {100 * sim_out['meta']['sc_prob']:.0f}% | **Median Winning Margin:** {sim_out['meta']['median_win_margin_s']:.2f}s",
        "",
        "## Win & Podium Probabilities (Top 6 Qualifiers)",
        "",
        "| Rank | Driver | Team | Grid | Quali | FP3 | FP2 Long Run | Win % | Podium % | Avg Pos | SC Win % | Clean Win % |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for rank, p in enumerate(sim_out["predictions"], start=1):
        lines.append(
            f"| {rank} | {p['code']} | {p['team']} | P{p['grid_pos']} | {p['quali_s']:.3f}s | {p['fp3_s']:.3f}s | {p['fp2_lr_s']:.3f}s | **{p['win_prob_pct']:.2f}%** | {p['podium_prob_pct']:.1f}% | {p['expected_finish_pos']:.2f} | {p['win_prob_sc_race_pct']:.1f}% | {p['win_prob_clean_race_pct']:.1f}% |"
        )
    (RESULTS_DIR / "prediction_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    models = build_driver_models(summary)
    sim_out = run_coupled_monte_carlo(models, n_sims=20000)
    save_outputs(summary, sim_out)
    print(f"Predicted Winner: {sim_out['predicted_winner']}")
    for p in sim_out["predictions"]:
        print(
            f"P{p['grid_pos']} -> {p['code']} ({p['team']:15s}) | Win={p['win_prob_pct']:5.2f}% | Podium={p['podium_prob_pct']:5.1f}% | AvgPos={p['expected_finish_pos']:.2f} | SC_Win={p['win_prob_sc_race_pct']:5.2f}% | Clean_Win={p['win_prob_clean_race_pct']:5.2f}%"
        )
