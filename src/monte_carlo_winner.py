"""Vectorized coupled 6-car 57-lap Monte Carlo race winner simulator for the 2026 Qatar GP."""
from __future__ import annotations

import json
import time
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
    "HARD": (0.046, 0.0012, 24.0),
    "MEDIUM": (0.078, 0.0028, 17.0),
    "SOFT": (0.145, 0.0085, 10.0),
}
COMP_TO_ID = {"HARD": 0, "MEDIUM": 1, "SOFT": 2}
OVERTAKE_ZONES = [
    {"id": "T1", "name": "Turn 1 (Main Straight + DRS)", "entry_kmh": 327, "apex_kmh": 165, "s": 0.145, "drs": True},
    {"id": "T6", "name": "Turn 6 (Slow Left Hairpin)", "entry_kmh": 234, "apex_kmh": 97, "s": 0.406, "drs": False},
    {"id": "T10", "name": "Turn 10 (Infield Left Hairpin)", "entry_kmh": 252, "apex_kmh": 147, "s": 0.582, "drs": False},
    {"id": "T16", "name": "Turn 16 (Final Exit Switchback)", "entry_kmh": 280, "apex_kmh": 162, "s": 0.916, "drs": True},
]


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
    st_speed_kmh: int
    i1_speed_kmh: int
    i2_speed_kmh: int
    peak_speed_kmh: int
    corner_apex_kmh: dict[str, int]
    dnf_prob: float
    strategy_options: list[tuple[tuple[str, str, str], tuple[int, int]]]


def build_driver_models(summary: dict[str, Any]) -> list[DriverModel]:
    """Calibrate driver simulation parameters from OpenF1 FP1-FP3, Quali, and 2026 season telemetry."""
    raw = summary["top6_drivers"]
    min_lr = min(d["practice"]["fp2_long_run_median_s"] for d in raw)
    min_season = min(d["season_2026"].get("season_rel_pace_s", 0.0) for d in raw)
    min_quali = min(d["quali"]["q3_s"] for d in raw)
    min_fp3 = min(d["practice"]["fp3_best_s"] for d in raw)

    lusail_anchor = 83.25
    models: list[DriverModel] = []

    for d in raw:
        code = d["code"]
        lr_delta = d["practice"]["fp2_long_run_median_s"] - min_lr
        sea_delta = d["season_2026"].get("season_rel_pace_s", 0.0) - min_season
        q_delta = d["quali"]["q3_s"] - min_quali
        fp3_delta = d["practice"]["fp3_best_s"] - min_fp3

        raw_delta = 0.30 * lr_delta + 0.25 * sea_delta + 0.35 * q_delta + 0.10 * fp3_delta
        rel_race_delta = 0.72 * raw_delta

        slope = float(d["practice"]["fp2_long_run_deg_slope_s_per_lap"])
        tyre_mgmt = float(np.clip(0.93 + 0.50 * max(slope, 0.0), 0.90, 1.12))

        vmax = float(d["quali"].get("st_speed_kmh", d["quali"]["max_speed_kmh"]))
        speed_bonus = float(np.clip((vmax - 321.0) * 0.03, -0.10, 0.12))
        st_spd = int(d["quali"].get("st_speed_kmh", vmax))
        i1_spd = int(d["quali"].get("i1_speed_kmh", 234))
        i2_spd = int(d["quali"].get("i2_speed_kmh", 315))
        peak_spd = int(d["quali"].get("peak_speed_kmh", 327))
        c_apex = dict(d["quali"].get("corner_apex_kmh", {"T1": 165, "T6": 97, "T7": 146, "T10": 147, "T12": 317, "T16": 162}))

        emp_dnf = float(d["season_2026"].get("dnf_rate", 0.05))
        dnf_prob = float(np.clip(0.30 * emp_dnf + 0.70 * 0.045, 0.030, 0.070))
        pace_std = 0.25 if code in ("ANT", "VER", "RUS") else 0.28

        if d["fresh_hard_sets_remaining"] >= 2:
            strat_opts = [
                (("MEDIUM", "HARD", "HARD"), (17, 37)),
                (("HARD", "MEDIUM", "HARD"), (19, 37)),
                (("HARD", "HARD", "MEDIUM"), (19, 39)),
            ]
        else:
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
                st_speed_kmh=st_spd,
                i1_speed_kmh=i1_spd,
                i2_speed_kmh=i2_spd,
                peak_speed_kmh=peak_spd,
                corner_apex_kmh=c_apex,
                dnf_prob=round(dnf_prob, 4),
                strategy_options=strat_opts,
            )
        )
    return sorted(models, key=lambda m: m.grid_pos)


def _build_corner_overtake_margins(models: list[DriverModel]) -> np.ndarray:
    """Return pairwise required margin (s) matrix of shape (n_drv, n_drv, 4) across T1, T6, T10, T16."""
    n = len(models)
    # Lower required margin = easier overtake at that corner
    # Base margins before DRS/tyre bonus calibrated to Lusail corner difficulty:
    # T1 (0.42s, easiest braking + DRS straight), T6 (0.58s hairpin), T10 (0.68s tight dive), T16 (0.60s exit switchback)
    base_zone = [0.42, 0.58, 0.68, 0.60]
    mat = np.zeros((n, n, 4), dtype=np.float64)
    for att in range(n):
        ma = models[att]
        for df in range(n):
            md = models[df]
            dst = ma.st_speed_kmh - md.st_speed_kmh
            dpk = ma.peak_speed_kmh - md.peak_speed_kmh
            di1 = ma.i1_speed_kmh - md.i1_speed_kmh
            di2 = ma.i2_speed_kmh - md.i2_speed_kmh
            dt1 = ma.corner_apex_kmh.get("T1", 165) - md.corner_apex_kmh.get("T1", 165)
            dt6 = ma.corner_apex_kmh.get("T6", 97) - md.corner_apex_kmh.get("T6", 97)
            dt10 = ma.corner_apex_kmh.get("T10", 147) - md.corner_apex_kmh.get("T10", 147)
            dt16 = ma.corner_apex_kmh.get("T16", 162) - md.corner_apex_kmh.get("T16", 162)

            # Edge reduces required passing margin
            edge_t1 = 0.025 * dst + 0.012 * dpk - 0.010 * (md.corner_apex_kmh.get("T16", 162) - ma.corner_apex_kmh.get("T16", 162)) + 0.006 * dt1
            edge_t6 = 0.022 * di1 + 0.015 * dt6
            edge_t10 = 0.018 * di2 + 0.015 * dt10
            edge_t16 = 0.020 * dt16 + 0.012 * dst

            mat[att, df, 0] = np.clip(base_zone[0] - edge_t1, 0.14, 0.80)
            mat[att, df, 1] = np.clip(base_zone[1] - edge_t6, 0.25, 0.92)
            mat[att, df, 2] = np.clip(base_zone[2] - edge_t10, 0.35, 1.02)
            mat[att, df, 3] = np.clip(base_zone[3] - edge_t16, 0.28, 0.94)
    return mat


def _precompute_deg_table(models: list[DriverModel], max_age: int = 35) -> np.ndarray:
    """Return degradation table of shape (n_drv, 3, max_age+1) without temp factor."""
    n_drv = len(models)
    table = np.zeros((n_drv, 3, max_age + 1), dtype=np.float64)
    ages = np.arange(max_age + 1, dtype=np.float64)
    for i, m in enumerate(models):
        for comp, cid in COMP_TO_ID.items():
            lin, quad, cliff = COMPOUND_DEG[comp]
            excess = np.maximum(0.0, ages - cliff)
            table[i, cid, :] = m.tyre_mgmt_factor * (lin * ages + quad * (excess ** 2))
    return table


def run_coupled_monte_carlo(
    models: list[DriverModel],
    n_sims: int = 2000000,
    batch_size: int = 100000,
    seed: int = 20261129,
    sc_prob: float = 0.72,
    vsc_prob: float = 0.22,
    track_temp_mean: float = 27.0,
) -> dict[str, Any]:
    """Run vectorized coupled 6-car 57-lap Monte Carlo simulation across n_sims races."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    n_drv = len(models)
    total_laps = 57
    max_stint = 27

    deg_table = _precompute_deg_table(models, max_age=35)
    zone_margins = _build_corner_overtake_margins(models)  # (n_drv, n_drv, 4)
    comp_offset_arr = np.array([COMPOUND_OFFSET["HARD"], COMPOUND_OFFSET["MEDIUM"], COMPOUND_OFFSET["SOFT"]], dtype=np.float64)

    base_pace_arr = np.array([m.base_race_pace_s for m in models], dtype=np.float64)
    pace_std_arr = np.array([m.pace_std_s for m in models], dtype=np.float64)
    grid_init_arr = np.array([(m.grid_pos - 1) * 0.34 for m in models], dtype=np.float64)
    dnf_prob_arr = np.array([m.dnf_prob for m in models], dtype=np.float64)

    # Teammate pairs (Mercedes: 0,1 | McLaren: 2,3 | Red Bull: 4,5)
    team_names = [m.team for m in models]
    unique_teams = list(dict.fromkeys(team_names))
    team_id_arr = np.array([unique_teams.index(t) for t in team_names], dtype=np.int32)

    # Strategy options encoded as (n_drv, 3_opts, 3_stints) and (n_drv, 3_opts, 2_pits)
    strat_comps = np.zeros((n_drv, 3, 3), dtype=np.int32)
    strat_pits = np.zeros((n_drv, 3, 2), dtype=np.int32)
    for i, m in enumerate(models):
        for o_idx, (comps, (p1, p2)) in enumerate(m.strategy_options):
            strat_comps[i, o_idx, :] = [COMP_TO_ID[c] for c in comps]
            strat_pits[i, o_idx, :] = [p1, p2]

    wins = np.zeros(n_drv, dtype=np.int64)
    podiums = np.zeros(n_drv, dtype=np.int64)
    dnfs = np.zeros(n_drv, dtype=np.int64)
    pos_counts = np.zeros((n_drv, n_drv), dtype=np.int64)
    finish_times_sum = np.zeros(n_drv, dtype=np.float64)
    finish_counts = np.zeros(n_drv, dtype=np.int64)
    sc_wins = np.zeros(n_drv, dtype=np.int64)
    clean_wins = np.zeros(n_drv, dtype=np.int64)
    sc_races = 0
    clean_races = 0
    zone_attempts = np.zeros(4, dtype=np.int64)
    zone_passes = np.zeros(4, dtype=np.int64)
    drv_passes_made = np.zeros((n_drv, 4), dtype=np.int64)
    drv_passes_lost = np.zeros((n_drv, 4), dtype=np.int64)
    pair_attempts = np.zeros((n_drv, n_drv, 4), dtype=np.int64)
    pair_passes = np.zeros((n_drv, n_drv, 4), dtype=np.int64)

    win_margins_sample: list[float] = []
    convergence_history = []
    if n_sims >= 1000000:
        checkpoints = [1000, 10000, 50000, 250000, 1000000, n_sims]
    else:
        checkpoints = [500, 1000, 2500, 5000, 10000, n_sims]
    checkpoints = sorted(set(c for c in checkpoints if c <= n_sims))
    cp_idx = 0

    green_pit_mean = 26.99
    sc_pit_mean = 12.95
    vsc_pit_mean = 17.54

    sims_done = 0
    while sims_done < n_sims:
        B = min(batch_size, n_sims - sims_done)

        # Weather & temp factor (B,)
        track_temp = rng.normal(track_temp_mean, 1.6, size=B)
        temp_factor = np.clip(1.0 + 0.012 * (track_temp - 28.0), 0.86, 1.30)

        # Safety Car & VSC masks (B, 58)
        sc_laps = np.zeros((B, total_laps + 1), dtype=bool)
        vsc_laps = np.zeros((B, total_laps + 1), dtype=bool)
        u_sc = rng.random(size=B)
        has_sc = u_sc < sc_prob
        sc_races += int(has_sc.sum())
        clean_races += int((~has_sc).sum())

        # Populate SC laps vectorized via boolean indexing
        sc_indices = np.flatnonzero(has_sc)
        if len(sc_indices) > 0:
            s_lap = rng.integers(3, 50, size=len(sc_indices))
            dur = rng.integers(3, 6, size=len(sc_indices))
            for k in range(5):
                mask_k = k < dur
                rows = sc_indices[mask_k]
                cols = np.minimum(total_laps, s_lap[mask_k] + k)
                sc_laps[rows, cols] = True
            # 30% chance of 2nd SC if s_lap < 35
            sec_mask = (rng.random(size=len(sc_indices)) < 0.30) & (s_lap < 35)
            sec_rows = sc_indices[sec_mask]
            if len(sec_rows) > 0:
                s2 = rng.integers(s_lap[sec_mask] + 8, 52)
                dur2 = rng.integers(3, 5, size=len(sec_rows))
                for k in range(4):
                    mk = k < dur2
                    sc_laps[sec_rows[mk], np.minimum(total_laps, s2[mk] + k)] = True

        clean_indices = np.flatnonzero(~has_sc)
        if len(clean_indices) > 0:
            has_vsc = rng.random(size=len(clean_indices)) < vsc_prob
            vsc_rows = clean_indices[has_vsc]
            if len(vsc_rows) > 0:
                v_lap = rng.integers(5, 52, size=len(vsc_rows))
                dur_v = rng.integers(2, 4, size=len(vsc_rows))
                for k in range(3):
                    mk = k < dur_v
                    vsc_laps[vsc_rows[mk], np.minimum(total_laps, v_lap[mk] + k)] = True

        # Driver jitter & DNF laps (B, n_drv)
        race_jitter = rng.normal(0.0, 0.25, size=(B, n_drv))
        dnf_lap = np.full((B, n_drv), 999, dtype=np.int32)
        u_dnf = rng.random(size=(B, n_drv))
        is_dnf_mask = u_dnf < dnf_prob_arr[None, :]
        dnf_lap[is_dnf_mask] = rng.integers(1, total_laps + 1, size=int(is_dnf_mask.sum()))

        # Strategy selection (B, n_drv)
        opt_choice = rng.integers(0, 3, size=(B, n_drv))
        drv_idx_grid = np.arange(n_drv)[None, :]
        plan_comps = strat_comps[drv_idx_grid, opt_choice, :]  # (B, n_drv, 3)
        base_p = strat_pits[drv_idx_grid, opt_choice, :]        # (B, n_drv, 2)
        p1 = np.clip(base_p[:, :, 0] + rng.integers(-2, 3, size=(B, n_drv)), 12, 26)
        p2 = np.clip(base_p[:, :, 1] + rng.integers(-2, 3, size=(B, n_drv)), p1 + 12, np.minimum(p1 + 27, 50))
        p2 = np.minimum(p2, total_laps - max_stint)

        cum_time = grid_init_arr[None, :] + rng.normal(0.0, 0.42, size=(B, n_drv))
        stint_idx = np.zeros((B, n_drv), dtype=np.int32)
        tyre_age = np.zeros((B, n_drv), dtype=np.int32)
        stops_done = np.zeros((B, n_drv), dtype=np.int32)
        alive = np.ones((B, n_drv), dtype=bool)
        row_arange = np.arange(B)

        for lap in range(1, total_laps + 1):
            is_sc = sc_laps[:, lap]      # (B,)
            is_vsc = vsc_laps[:, lap]    # (B,)
            is_caution = is_sc | is_vsc

            # DNF update
            alive &= (lap < dnf_lap)

            # Sort cars by cum_time (dead cars pushed to end via +1e12)
            sort_keys = np.where(alive, cum_time, 1e12)
            order = np.argsort(sort_keys, axis=1)  # (B, n_drv)
            ordered_times = np.take_along_axis(cum_time, order, axis=1)
            gap_ahead_ord = np.full((B, n_drv), 999.0, dtype=np.float64)
            gap_ahead_ord[:, 1:] = ordered_times[:, 1:] - ordered_times[:, :-1]

            # Map gap_ahead back to driver index
            gap_ahead = np.empty((B, n_drv), dtype=np.float64)
            gap_ahead[row_arange[:, None], order] = gap_ahead_ord

            # Planned pit lap
            next_plan = np.where(stops_done == 0, p1, np.where(stops_done == 1, p2, 999))
            can_pit = alive & (stops_done < 2)
            must_pit_cap = tyre_age >= (max_stint - 1)
            planned_hit = lap >= next_plan
            opp_sc = is_caution[:, None] & ((next_plan - lap) <= 5) & (lap >= 10) & ((total_laps - lap) <= (2 - stops_done) * max_stint)
            pitted = can_pit & (must_pit_cap | planned_hit | opp_sc)

            # Update stints for pitted cars
            stops_done = np.where(pitted, stops_done + 1, stops_done)
            stint_idx = np.where(pitted, np.minimum(stint_idx + 1, 2), stint_idx)
            tyre_age = np.where(pitted, 0, tyre_age)

            # Active compound ID (B, n_drv)
            comp_id = np.take_along_axis(plan_comps, stint_idx[:, :, None], axis=2)[:, :, 0]
            age_clamped = np.minimum(tyre_age, 35)
            deg_s = temp_factor[:, None] * deg_table[drv_idx_grid, comp_id, age_clamped]

            lap_noise = rng.normal(0.0, 1.0, size=(B, n_drv)) * pace_std_arr[None, :]
            fuel_pen = 0.055 * (total_laps - lap)
            base_lap = (
                base_pace_arr[None, :]
                + race_jitter
                + comp_offset_arr[comp_id]
                + deg_s
                + fuel_pen
                + (3.8 if lap == 1 else 0.0)
            )

            lap_t = np.where(
                is_sc[:, None],
                base_lap * 1.38,
                np.where(is_vsc[:, None], base_lap * 1.24 + 0.5 * lap_noise, base_lap + lap_noise),
            )

            # Coupled Lusail 4-corner dirty air & overtaking on green-flag laps (sequential across ranks 1..5)
            green = ~is_caution
            if np.any(green):
                ord_pitted = np.take_along_axis(pitted, order, axis=1)
                ord_alive = np.take_along_axis(alive, order, axis=1)
                ord_cum = np.take_along_axis(cum_time, order, axis=1)
                ord_lapt = np.take_along_axis(lap_t, order, axis=1)
                ord_age = np.take_along_axis(tyre_age, order, axis=1)
                u_zone_mat = rng.random(size=(B, n_drv))

                # Track proposed times rank by rank (only 5 iterations!)
                ord_prop = ord_cum + ord_lapt
                for r in range(1, n_drv):
                    gap_r = gap_ahead_ord[:, r]
                    active_r = green & ord_alive[:, r] & (~ord_pitted[:, r]) & (~ord_pitted[:, r - 1]) & (gap_r < 1.35)
                    if not np.any(active_r):
                        continue

                    att_idx = order[active_r, r]
                    def_idx = order[active_r, r - 1]
                    in_drs = gap_r[active_r] < 1.00
                    uz = u_zone_mat[active_r, r]
                    # Zone selection shifted toward T1/T16 when DRS is active (<1.0s)
                    # DRS:     T1 0.60, T6 0.16, T10 0.08, T16 0.16
                    # Non-DRS: T1 0.38, T6 0.30, T10 0.16, T16 0.16
                    t1_c = np.where(in_drs, 0.60, 0.38)
                    t6_c = np.where(in_drs, 0.76, 0.68)
                    t10_c = np.where(in_drs, 0.84, 0.84)
                    z_sel = np.where(uz < t1_c, 0, np.where(uz < t6_c, 1, np.where(uz < t10_c, 2, 3)))

                    req_margin = zone_margins[att_idx, def_idx, z_sel]
                    drs_swing = np.where(in_drs & ((z_sel == 0) | (z_sel == 3)), 0.12, 0.0)
                    age_diff = np.clip(ord_age[active_r, r - 1] - ord_age[active_r, r], -8, 12)
                    tyre_swing = 0.012 * age_diff
                    eff_margin = np.maximum(0.08, req_margin - drs_swing - tyre_swing)

                    prop_dirty_a = ord_prop[active_r, r] + 0.28
                    ahead_t_a = ord_prop[active_r, r - 1]
                    ok_a = prop_dirty_a < (ahead_t_a - eff_margin)
                    new_prop_a = np.where(ok_a, prop_dirty_a + 0.25, np.maximum(prop_dirty_a, ahead_t_a + 0.36))
                    ord_prop[active_r, r] = new_prop_a

                    # Vectorized corner overtake counters via C bincount
                    zone_attempts += np.bincount(z_sel, minlength=4)
                    if np.any(ok_a):
                        z_ok = z_sel[ok_a]
                        att_ok = att_idx[ok_a]
                        def_ok = def_idx[ok_a]
                        zone_passes += np.bincount(z_ok, minlength=4)
                        drv_passes_made += np.bincount(att_ok * 4 + z_ok, minlength=n_drv * 4).reshape(n_drv, 4)
                        drv_passes_lost += np.bincount(def_ok * 4 + z_ok, minlength=n_drv * 4).reshape(n_drv, 4)
                        pair_passes += np.bincount((att_ok * n_drv + def_ok) * 4 + z_ok, minlength=n_drv * n_drv * 4).reshape(n_drv, n_drv, 4)
                    pair_attempts += np.bincount((att_idx * n_drv + def_idx) * 4 + z_sel, minlength=n_drv * n_drv * 4).reshape(n_drv, n_drv, 4)

                # Map updated green lap_t back
                updated_lapt_ord = ord_prop - ord_cum
                lap_t_green_mapped = np.empty_like(lap_t)
                lap_t_green_mapped[row_arange[:, None], order] = updated_lapt_ord
                lap_t = np.where(green[:, None], lap_t_green_mapped, lap_t)

            # Pit stop time loss & teammate double-stack
            if np.any(pitted):
                pit_mean = np.where(is_sc[:, None], sc_pit_mean, np.where(is_vsc[:, None], vsc_pit_mean, green_pit_mean))
                pit_std = np.where(is_sc[:, None], 0.75, np.where(is_vsc[:, None], 0.85, 0.95))
                pit_loss = np.maximum(9.5, pit_mean + rng.normal(0.0, 1.0, size=(B, n_drv)) * pit_std)

                # Double-stack check: teams are pairs (0,1), (2,3), (4,5)
                for a, b in ((0, 1), (2, 3), (4, 5)):
                    both = pitted[:, a] & pitted[:, b]
                    if np.any(both):
                        b_behind = cum_time[:, b] > cum_time[:, a]
                        ds_pen = rng.uniform(1.8, 3.2, size=B)
                        pit_loss[:, b] += np.where(both & b_behind, ds_pen, 0.0)
                        pit_loss[:, a] += np.where(both & (~b_behind), ds_pen, 0.0)

                lap_t = np.where(pitted, lap_t + pit_loss, lap_t)

            cum_time = np.where(alive, cum_time + lap_t, cum_time)
            tyre_age = np.where(alive, tyre_age + 1, tyre_age)

            # Safety car pack compression
            if lap < total_laps and np.any(is_sc):
                sc_sort_keys = np.where(alive, cum_time, 1e12)
                sc_ord = np.argsort(sc_sort_keys, axis=1)
                sc_ord_t = np.take_along_axis(cum_time, sc_ord, axis=1)
                lead_t = sc_ord_t[:, 0:1]
                targets = lead_t + np.arange(n_drv)[None, :] * 0.65
                compressed_ord = np.where(sc_ord_t > targets, 0.35 * sc_ord_t + 0.65 * targets, sc_ord_t)
                compressed = np.empty_like(cum_time)
                compressed[row_arange[:, None], sc_ord] = compressed_ord
                cum_time = np.where(is_sc[:, None] & alive, compressed, cum_time)

        # Final classification for batch B
        final_keys = np.where(alive, cum_time, 1e12 - dnf_lap)
        final_order = np.argsort(final_keys, axis=1)  # (B, n_drv)

        # Accumulate position counts
        for pos in range(n_drv):
            drv_at_pos = final_order[:, pos]
            np.add.at(pos_counts[:, pos], drv_at_pos, 1)

        winners = final_order[:, 0]
        winner_alive = alive[row_arange, winners]
        valid_winners = winners[winner_alive]
        np.add.at(wins, valid_winners, 1)
        np.add.at(sc_wins, winners[winner_alive & has_sc], 1)
        np.add.at(clean_wins, winners[winner_alive & (~has_sc)], 1)

        for pos in range(3):
            p_drv = final_order[:, pos]
            p_alive = alive[row_arange, p_drv]
            np.add.at(podiums, p_drv[p_alive], 1)

        dnfs += (~alive).sum(axis=0)
        finish_times_sum += np.where(alive, cum_time, 0.0).sum(axis=0)
        finish_counts += alive.sum(axis=0)

        # Sample win margins for median/mean calculation
        if len(win_margins_sample) < 50000:
            ord_final_t = np.take_along_axis(cum_time, final_order, axis=1)
            both_alive = alive[row_arange, final_order[:, 0]] & alive[row_arange, final_order[:, 1]]
            margins = (ord_final_t[both_alive, 1] - ord_final_t[both_alive, 0])[:5000]
            win_margins_sample.extend(margins.tolist())

        sims_done += B
        while cp_idx < len(checkpoints) and sims_done >= checkpoints[cp_idx]:
            probs = {models[i].code: round(100.0 * int(wins[i]) / sims_done, 3) for i in range(n_drv)}
            convergence_history.append({"n_sims": sims_done, "win_probs": probs})
            cp_idx += 1

    elapsed_s = time.perf_counter() - t0

    tot_att = int(zone_attempts.sum())
    tot_pass = int(zone_passes.sum())
    zones_summary = []
    for z_idx, z_meta in enumerate(OVERTAKE_ZONES):
        att_z = int(zone_attempts[z_idx])
        pas_z = int(zone_passes[z_idx])
        zones_summary.append({
            "id": z_meta["id"],
            "name": z_meta["name"],
            "entry_kmh": z_meta["entry_kmh"],
            "apex_kmh": z_meta["apex_kmh"],
            "s": z_meta["s"],
            "drs": z_meta["drs"],
            "attempts_per_race": round(att_z / n_sims, 3),
            "passes_per_race": round(pas_z / n_sims, 3),
            "success_rate_pct": round(100.0 * pas_z / max(att_z, 1), 1),
            "share_of_passes_pct": round(100.0 * pas_z / max(tot_pass, 1), 1),
        })

    # Analytical + MC pairwise corner overtake probabilities (attacker -> defender per corner)
    # Using exact MC pass rate per pair-zone where sample >= 50 battles, backed by calibrated margin threshold
    pair_zone_prob = {}
    for a, ma in enumerate(models):
        pair_zone_prob[ma.code] = {}
        for d, md in enumerate(models):
            if a == d:
                pair_zone_prob[ma.code][md.code] = None
                continue
            z_probs = {}
            for z_idx, z_meta in enumerate(OVERTAKE_ZONES):
                cnt = int(pair_attempts[a, d, z_idx])
                if cnt >= 50:
                    prob = 100.0 * int(pair_passes[a, d, z_idx]) / cnt
                else:
                    # Baseline expectation inside <1.0s DRS/attack window using calibrated pace + corner margin
                    pace_swing = (md.base_race_pace_s - ma.base_race_pace_s) + (0.12 if z_meta["drs"] else 0.0)
                    req = float(zone_margins[a, d, z_idx])
                    prob = float(np.clip(50.0 + (pace_swing - req + 0.15) * 45.0, 5.0, 88.0))
                z_probs[z_meta["id"]] = round(prob, 1)
            tot_pair_att = int(pair_attempts[a, d, :].sum())
            tot_pair_pas = int(pair_passes[a, d, :].sum())
            z_probs["ALL"] = round(100.0 * tot_pair_pas / max(tot_pair_att, 1), 1)
            pair_zone_prob[ma.code][md.code] = z_probs

    predictions = []
    for i, m in enumerate(models):
        win_p = 100.0 * int(wins[i]) / n_sims
        pod_p = 100.0 * int(podiums[i]) / n_sims
        dnf_p = 100.0 * int(dnfs[i]) / n_sims
        avg_fin = sum((p + 1) * int(pos_counts[i, p]) for p in range(n_drv)) / n_sims
        avg_time_min = (float(finish_times_sum[i]) / max(int(finish_counts[i]), 1)) / 60.0
        sc_win_p = 100.0 * int(sc_wins[i]) / max(sc_races, 1)
        clean_win_p = 100.0 * int(clean_wins[i]) / max(clean_races, 1)
        se_pct = 100.0 * np.sqrt((int(wins[i]) / n_sims) * (1.0 - int(wins[i]) / n_sims) / n_sims)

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
            "st_speed_kmh": m.st_speed_kmh,
            "i1_speed_kmh": m.i1_speed_kmh,
            "i2_speed_kmh": m.i2_speed_kmh,
            "peak_speed_kmh": m.peak_speed_kmh,
            "passes_made_per_race": round(float(drv_passes_made[i].sum()) / n_sims, 2),
            "passes_lost_per_race": round(float(drv_passes_lost[i].sum()) / n_sims, 2),
            "passes_made_by_zone": {OVERTAKE_ZONES[z]["id"]: round(float(drv_passes_made[i, z]) / n_sims, 3) for z in range(4)},
            "win_prob_pct": round(win_p, 2),
            "win_prob_se_pct": round(float(se_pct), 3),
            "podium_prob_pct": round(pod_p, 2),
            "dnf_prob_pct": round(dnf_p, 2),
            "expected_finish_pos": round(avg_fin, 2),
            "expected_race_time_min": round(avg_time_min, 2),
            "win_prob_sc_race_pct": round(sc_win_p, 2),
            "win_prob_clean_race_pct": round(clean_win_p, 2),
            "position_distribution_pct": [round(100.0 * int(pos_counts[i, p]) / n_sims, 2) for p in range(n_drv)],
            "primary_strategy": f"{m.strategy_options[0][0][0]}->{m.strategy_options[0][0][1]}->{m.strategy_options[0][0][2]} @ L{m.strategy_options[0][1][0]},{m.strategy_options[0][1][1]}",
        })

    predictions_sorted = sorted(predictions, key=lambda x: x["win_prob_pct"], reverse=True)

    return {
        "meta": {
            "n_sims": n_sims,
            "runtime_sec": round(elapsed_s, 2),
            "seed": seed,
            "total_laps": total_laps,
            "max_stint_cap": max_stint,
            "sc_prob": sc_prob,
            "vsc_prob": vsc_prob,
            "sc_races_simulated": sc_races,
            "clean_races_simulated": clean_races,
            "median_win_margin_s": round(float(np.median(win_margins_sample)), 2) if win_margins_sample else 0.0,
            "mean_win_margin_s": round(float(np.mean(win_margins_sample)), 2) if win_margins_sample else 0.0,
        },
        "predicted_winner": predictions_sorted[0]["code"],
        "predictions": predictions_sorted,
        "overtake_analytics": {
            "battles_per_race": round(tot_att / n_sims, 2),
            "passes_per_race": round(tot_pass / n_sims, 2),
            "overall_success_rate_pct": round(100.0 * tot_pass / max(tot_att, 1), 1),
            "zones": zones_summary,
            "zone_margins": np.round(zone_margins, 3).tolist(),
            "driver_order": [m.code for m in models],
            "pairwise_pass_prob_pct": pair_zone_prob,
        },
        "convergence": convergence_history,
    }


def save_outputs(summary: dict[str, Any], sim_out: dict[str, Any]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    combined = {
        "event": summary["event"],
        "circuit": summary.get("circuit"),
        "weather_by_session": summary["weather_by_session"],
        "telemetry": summary["top6_drivers"],
        "simulation": sim_out,
    }
    SIM_RESULTS_PATH.write_text(json.dumps(combined, indent=2), encoding="utf-8")

    df = pd.DataFrame(sim_out["predictions"])
    df.to_csv(RESULTS_DIR / "winner_predictions.csv", index=False)

    top = sim_out["predictions"][0]
    lines = [
        "# 2026 Qatar Grand Prix — Top-6 Monte Carlo Winner Prediction",
        "",
        f"**Predicted Race Winner:** **{top['full_name']} ({top['code']}, {top['team']})** — **{top['win_prob_pct']:.2f}%** Win Probability (±{top['win_prob_se_pct']:.3f}% SE)",
        f"- **Simulations Run:** {sim_out['meta']['n_sims']:,} coupled 57-lap races in **{sim_out['meta']['runtime_sec']:.2f}s**",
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
    lines.extend([
        "",
        "## Lusail Corner Overtake & Speed Trap Simulation",
        "",
        f"- **Simulated Battles/Race (Gap < 1.35s):** {sim_out['overtake_analytics']['battles_per_race']:.2f} | **Completed Passes/Race:** {sim_out['overtake_analytics']['passes_per_race']:.2f} ({sim_out['overtake_analytics']['overall_success_rate_pct']:.1f}% per follow lap)",
        "",
        "| Corner Zone | Entry | Apex | DRS | Attempts/Race | Passes/Race | Lap Success % | Share of Passes |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for z in sim_out["overtake_analytics"]["zones"]:
        lines.append(
            f"| {z['id']} — {z['name']} | {z['entry_kmh']} km/h | {z['apex_kmh']} km/h | {'YES' if z['drs'] else 'NO'} | {z['attempts_per_race']:.2f} | {z['passes_per_race']:.3f} | {z['success_rate_pct']:.1f}% | **{z['share_of_passes_pct']:.1f}%** |"
        )
    (RESULTS_DIR / "prediction_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    models = build_driver_models(summary)
    sim_out = run_coupled_monte_carlo(models, n_sims=2000000)
    save_outputs(summary, sim_out)
    print(f"Completed {sim_out['meta']['n_sims']:,} simulations in {sim_out['meta']['runtime_sec']:.2f}s | Winner: {sim_out['predicted_winner']}")
    for p in sim_out["predictions"]:
        print(
            f"P{p['grid_pos']} -> {p['code']} ({p['team']:15s}) | Win={p['win_prob_pct']:5.2f}% (±{p['win_prob_se_pct']:.3f}%) | Podium={p['podium_prob_pct']:5.1f}% | AvgPos={p['expected_finish_pos']:.2f} | SC_Win={p['win_prob_sc_race_pct']:5.2f}% | Clean_Win={p['win_prob_clean_race_pct']:5.2f}%"
        )
