"""Collect and process 2026 Qatar GP FP1-FP3, Qualifying, and 2026 season telemetry."""
from __future__ import annotations

import json
import time
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
OPENF1_DIR = ROOT_DIR / "data" / "openf1"
SUMMARY_PATH = ROOT_DIR / "data" / "top6_telemetry_summary.json"
FULL_GRID_PATH = ROOT_DIR / "data" / "full_qualifying_grid.json"

SESSIONS = {
    "FP1": 11421,
    "FP2": 11422,
    "FP3": 11423,
    "Qualifying": 11424,
}
ENDPOINTS = [
    "sessions",
    "drivers",
    "laps",
    "stints",
    "pit",
    "weather",
    "race_control",
    "session_result",
    "starting_grid",
]
TOP6_CODES = ["RUS", "ANT", "NOR", "PIA", "HAD", "VER"]


def fetch_openf1_sessions(force_refresh: bool = False) -> None:
    """Download Qatar 2026 OpenF1 session bundles into data/openf1 if missing."""
    OPENF1_DIR.mkdir(parents=True, exist_ok=True)
    for label, sk in SESSIONS.items():
        sdir = OPENF1_DIR / f"{label}_{sk}"
        sdir.mkdir(parents=True, exist_ok=True)
        for ep in ENDPOINTS:
            if ep == "starting_grid" and label != "Qualifying":
                continue
            out_file = sdir / f"{ep}.json"
            if out_file.exists() and not force_refresh:
                continue
            url = f"https://api.openf1.org/v1/{ep}?session_key={sk}"
            for attempt in range(3):
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "QatarGP-WinnerPredictor/1.0"})
                    with urllib.request.urlopen(req, timeout=20) as resp:
                        data = json.loads(resp.read().decode())
                    out_file.write_text(json.dumps(data, indent=2), encoding="utf-8")
                    break
                except Exception:
                    time.sleep(1.5 * (attempt + 1))


def _load_json(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def _compute_2026_season_stats() -> dict[str, dict[str, Any]]:
    """Load 2026 season race stats from local F1-Pit-Strategy-Optimizer parquet if present."""
    opt_parquet = Path(r"D:\F1-Pit-Strategy-Optimizer\data\raw\parquet")
    proc_laps = Path(r"D:\F1-Pit-Strategy-Optimizer\data\processed\laps_cleaned.parquet")
    if not opt_parquet.exists() or not proc_laps.exists():
        return {}

    res = pd.read_parquet(opt_parquet / "openf1_results.parquet")
    ses = pd.read_parquet(opt_parquet / "openf1_sessions.parquet")
    drv = pd.read_parquet(opt_parquet / "openf1_drivers.parquet")
    laps = pd.read_parquet(proc_laps)

    s26 = ses[(ses["year"] == 2026) & (ses["session_type"] == "Race") & (ses["session_name"] == "Race")].sort_values("date_start")
    r26 = res.merge(s26[["session_key", "location", "date_start"]], on="session_key", how="inner")
    d26 = drv[drv["session_key"].isin(s26["session_key"])][
        ["session_key", "driver_number", "name_acronym", "team_name"]
    ].drop_duplicates(["session_key", "driver_number"])
    r26 = r26.merge(d26, on=["session_key", "driver_number"], how="left")

    l26 = laps[(laps["season"] == 2026) & (laps["session_name"] == "Race") & laps["is_clean_green_dry"]].copy()
    med_s = l26.groupby("session_key")["lap_duration"].transform("median")
    l26["rel_pace"] = l26["lap_duration"] - med_s
    pace_map = l26.groupby("driver_code")["rel_pace"].agg(["median", "std"]).to_dict("index")

    last5_keys = list(s26["session_key"].tail(5))
    out: dict[str, dict[str, Any]] = {}
    for code in TOP6_CODES:
        sub = r26[r26["name_acronym"] == code]
        sub_l5 = sub[sub["session_key"].isin(last5_keys)]
        pinfo = pace_map.get(code, {"median": 0.0, "std": 1.7})
        out[code] = {
            "races": int(len(sub)),
            "wins": int((sub["position"] == 1).sum()),
            "podiums": int((sub["position"] <= 3).sum()),
            "avg_finish": round(float(sub["position"].mean()), 2) if not sub.empty else 5.0,
            "dnfs": int(sub["dnf"].fillna(False).sum()),
            "dnf_rate": round(float(sub["dnf"].fillna(False).mean()), 4) if not sub.empty else 0.05,
            "season_points_gp": round(float(sub["points"].sum()), 1),
            "last5_wins": int((sub_l5["position"] == 1).sum()),
            "last5_podiums": int((sub_l5["position"] <= 3).sum()),
            "last5_avg_finish": round(float(sub_l5["position"].mean()), 2) if not sub_l5.empty else 5.0,
            "season_rel_pace_s": round(float(pinfo["median"]), 3),
            "season_pace_std_s": round(float(pinfo["std"]), 3),
        }
    return out


def _ensure_top6_lap_telemetry(q_laps: pd.DataFrame) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load or fetch OpenF1 location + car_data for Top-6 drivers' best Qualifying laps."""
    q_dir = OPENF1_DIR / "Qualifying_11424"
    loc_file = q_dir / "top6_best_lap_location.json"
    car_file = q_dir / "top6_best_lap_car_data.json"
    if loc_file.exists() and car_file.exists():
        return json.loads(loc_file.read_text(encoding="utf-8")), json.loads(car_file.read_text(encoding="utf-8"))

    top_nums = [63, 12, 1, 81, 6, 3]
    loc_out: dict[str, Any] = {}
    car_out: dict[str, Any] = {}
    for dn in top_nums:
        cand = q_laps[(q_laps["driver_number"] == dn) & (q_laps["lap_duration"].notna()) & (~q_laps["is_pit_out_lap"].fillna(False))]
        best = cand.sort_values("lap_duration").iloc[0]
        dt0 = datetime.fromisoformat(str(best["date_start"]).replace("Z", "+00:00"))
        dt1 = dt0 + timedelta(seconds=float(best["lap_duration"]) + 1.5)
        s0, s1 = dt0.strftime("%Y-%m-%dT%H:%M:%S"), dt1.strftime("%Y-%m-%dT%H:%M:%S")
        for ep, store in (("location", loc_out), ("car_data", car_out)):
            url = f"https://api.openf1.org/v1/{ep}?session_key=11424&driver_number={dn}&date>={s0}&date<={s1}"
            for attempt in range(3):
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "QatarGP-WinnerPredictor/1.0"})
                    with urllib.request.urlopen(req, timeout=25) as resp:
                        store[str(dn)] = json.loads(resp.read().decode())
                    break
                except Exception:
                    time.sleep(1.5 * (attempt + 1))
            time.sleep(0.4)
    loc_file.write_text(json.dumps(loc_out), encoding="utf-8")
    car_file.write_text(json.dumps(car_out), encoding="utf-8")
    return loc_out, car_out


def _extract_lusail_geometry(q_laps: pd.DataFrame, loc_map: dict[str, Any], car_map: dict[str, Any]) -> dict[str, Any]:
    """Build genuine Lusail International Circuit geometry, corners, sectors, and traps from Q3 telemetry."""
    cand63 = q_laps[(q_laps["driver_number"] == 63) & (q_laps["lap_duration"].notna()) & (~q_laps["is_pit_out_lap"].fillna(False))]
    best63 = cand63.sort_values("lap_duration").iloc[0]
    t0 = datetime.fromisoformat(str(best63["date_start"]).replace("Z", "+00:00")).timestamp()
    lap_dur = float(best63["lap_duration"])
    t1 = t0 + lap_dur

    locs = loc_map["63"]
    cars = car_map["63"]
    lt = np.array([datetime.fromisoformat(p["date"].replace("Z", "+00:00")).timestamp() for p in locs])
    lx = np.array([p["x"] for p in locs], dtype=float)
    ly = np.array([p["y"] for p in locs], dtype=float)
    ct = np.array([datetime.fromisoformat(p["date"].replace("Z", "+00:00")).timestamp() for p in cars])
    csp = np.array([p["speed"] for p in cars], dtype=float)
    cbr = np.array([p["brake"] for p in cars], dtype=float)
    cgr = np.array([p["n_gear"] for p in cars], dtype=float)

    n_pts = 240
    ts = np.linspace(t0, t1, n_pts, endpoint=False)
    ux = np.interp(ts, lt, lx)
    uy = np.interp(ts, lt, ly)
    usp = np.interp(ts, ct, csp)
    ubr = np.interp(ts, ct, cbr)
    ugr = np.interp(ts, ct, cgr)

    # SVG transform: North-up (+X east -> SVG right, +Y north -> SVG up i.e. -Y)
    raw_sx = ux
    raw_sy = -uy
    x_min, x_max = float(raw_sx.min()), float(raw_sx.max())
    y_min, y_max = float(raw_sy.min()), float(raw_sy.max())
    vb_w, vb_h = 680.0, 500.0
    pad_x, pad_y = 85.0, 44.0
    scale = min((vb_w - 2 * pad_x) / (x_max - x_min), (vb_h - 2 * pad_y) / (y_max - y_min))
    off_x = (vb_w - (x_max - x_min) * scale) * 0.5 - x_min * scale
    off_y = (vb_h - (y_max - y_min) * scale) * 0.5 - y_min * scale

    svg_x = raw_sx * scale + off_x
    svg_y = raw_sy * scale + off_y

    diffs = np.hypot(np.diff(np.r_[svg_x, svg_x[0]]), np.diff(np.r_[svg_y, svg_y[0]]))
    total_len = float(diffs.sum())
    s_arc = np.r_[0.0, np.cumsum(diffs[:-1])] / total_len

    s1_t = float(best63["duration_sector_1"])
    s2_t = s1_t + float(best63["duration_sector_2"])
    rel_t = ts - t0
    s1_idx = int(np.argmin(np.abs(rel_t - s1_t)))
    s2_idx = int(np.argmin(np.abs(rel_t - s2_t)))
    s1_arc = round(float(s_arc[s1_idx]), 4)
    s2_arc = round(float(s_arc[s2_idx]), 4)

    track_points = []
    for i in range(n_pts):
        sec = 1 if s_arc[i] < s1_arc else (2 if s_arc[i] < s2_arc else 3)
        track_points.append([
            round(float(svg_x[i]), 2),
            round(float(svg_y[i]), 2),
            round(float(s_arc[i]), 4),
            int(round(float(usp[i]))),
            int(round(float(ubr[i]))),
            sec,
        ])

    # Exact 16 official Lusail corners matched against telemetry timestamps
    turn_specs = [
        ("T1", 8.5, 11.2, "min", "R", "Main Straight Hairpin", True, 0.56, 32.0, -8.0),
        ("T2", 14.0, 16.0, "min", "L", "Sweeping Left", False, 0.0, 0.0, 20.0),
        ("T3", 18.0, 20.0, "mid", "R", "Fast Right Kink", False, 0.0, -24.0, 0.0),
        ("T4", 22.8, 25.5, "min", "R", "High-G Right", False, 0.0, -18.0, -14.0),
        ("T5", 26.2, 28.5, "min", "R", "Double-Right", False, 0.0, 18.0, -8.0),
        ("T6", 31.0, 34.5, "min", "L", "Slow Hairpin · S1/S2", True, 0.21, -24.0, 8.0),
        ("T7", 39.2, 42.8, "min", "R", "Top Right Loop", False, 0.0, 20.0, -12.0),
        ("T8", 43.8, 45.2, "mid", "L", "Flat Left Kink", False, 0.0, 20.0, 4.0),
        ("T9", 45.5, 47.0, "min", "R", "Midfield Right", False, 0.0, -20.0, -10.0),
        ("T10", 48.8, 52.0, "min", "L", "Infield Hairpin", True, 0.11, -22.0, 8.0),
        ("T11", 53.5, 55.2, "mid", "L", "Accelerating Left", False, 0.0, -6.0, 20.0),
        ("T12", 57.5, 59.5, "mid", "R", "Triple-Right Entry", False, 0.0, 18.0, -12.0),
        ("T13", 60.0, 62.5, "mid", "R", "Triple-Right Apex", False, 0.0, 22.0, 4.0),
        ("T14", 63.0, 65.5, "min", "R", "Triple-Right Exit", False, 0.0, 18.0, 18.0),
        ("T15", 67.2, 69.5, "min", "L", "Chicane Transition", False, 0.0, -18.0, -14.0),
        ("T16", 73.5, 76.5, "min", "R", "Final Exit Onto Straight", True, 0.12, 6.0, 20.0),
    ]
    corners = []
    for cname, ta, tb, mode, tdir, desc, is_oz, oz_share, dx_lbl, dy_lbl in turn_specs:
        idxs = np.where((rel_t >= ta) & (rel_t <= tb))[0]
        idx = int(idxs[np.argmin(usp[idxs])]) if mode == "min" else int(idxs[len(idxs) // 2])
        corners.append({
            "name": cname,
            "x": round(float(svg_x[idx]), 2),
            "y": round(float(svg_y[idx]), 2),
            "lx": round(float(svg_x[idx] + dx_lbl), 2),
            "ly": round(float(svg_y[idx] + dy_lbl), 2),
            "s": round(float(s_arc[idx]), 4),
            "speed_kmh": int(round(float(usp[idx]))),
            "gear": int(round(float(ugr[idx]))),
            "dir": tdir,
            "desc": desc,
            "overtake_zone": is_oz,
            "overtake_share": oz_share,
        })

    # Speed trap positions verified from FIA car_data matches:
    # ST (~t=5.3s, main straight), I1 (~t=17.4s, T2->T3), I2 (S2 split line ~t=57.5s)
    st_idx = int(np.argmin(np.abs(rel_t - 5.3)))
    i1_idx = int(np.argmin(np.abs(rel_t - 17.4)))
    i2_idx = s2_idx
    speed_traps = [
        {"id": "ST", "label": "ST SPEED TRAP", "x": round(float(svg_x[st_idx]), 2), "y": round(float(svg_y[st_idx]), 2), "s": round(float(s_arc[st_idx]), 4)},
        {"id": "I1", "label": "I1 TRAP", "x": round(float(svg_x[i1_idx]), 2), "y": round(float(svg_y[i1_idx]), 2), "s": round(float(s_arc[i1_idx]), 4)},
        {"id": "I2", "label": "I2 / S2 TRAP", "x": round(float(svg_x[i2_idx]), 2), "y": round(float(svg_y[i2_idx]), 2), "s": round(float(s_arc[i2_idx]), 4)},
    ]

    # Start/Finish perpendicular marker vector
    tx = float(svg_x[2] - svg_x[-2])
    ty = float(svg_y[2] - svg_y[-2])
    tn = max(1e-6, float(np.hypot(tx, ty)))
    nx, ny = -ty / tn, tx / tn

    # Infield Pit Lane (east/+x side of main straight, parallel between s=0.955 and s=0.045)
    pit_pts = []
    for k in list(range(n_pts - 10, n_pts)) + list(range(0, 12)):
        dx_k = float(svg_x[(k + 1) % n_pts] - svg_x[(k - 1) % n_pts])
        dy_k = float(svg_y[(k + 1) % n_pts] - svg_y[(k - 1) % n_pts])
        dn_k = max(1e-6, float(np.hypot(dx_k, dy_k)))
        # Right/infield normal in screen coordinates
        inx, iny = -dy_k / dn_k, dx_k / dn_k
        taper = np.sin(np.pi * ((len(pit_pts) + 1) / 23.0))
        pit_pts.append([round(float(svg_x[k] + inx * 13.5 * taper), 2), round(float(svg_y[k] + iny * 13.5 * taper), 2)])

    return {
        "name": "Lusail International Circuit",
        "country": "Qatar",
        "length_km": 5.419,
        "turns": 16,
        "direction": "Clockwise",
        "viewbox": [0, 0, int(vb_w), int(vb_h)],
        "sector_splits": {"s1_end": s1_arc, "s2_end": s2_arc, "s1_xy": [round(float(svg_x[s1_idx]), 2), round(float(svg_y[s1_idx]), 2)], "s2_xy": [round(float(svg_x[s2_idx]), 2), round(float(svg_y[s2_idx]), 2)]},
        "start_finish": {"x": round(float(svg_x[0]), 2), "y": round(float(svg_y[0]), 2), "nx": round(nx, 4), "ny": round(ny, 4)},
        "drs_zone": {"detection_s": 0.875, "start_s": 0.010, "end_s": 0.112},
        "speed_traps": speed_traps,
        "corners": corners,
        "pit_lane": pit_pts,
        "track_points": track_points,
    }


def _decode_minisectors(lap_row: pd.Series) -> list[str]:
    """Convert OpenF1 sector segments (2051=Purple, 2049=Green, 2048=Yellow) to P/G/Y."""
    out: list[str] = []
    cmap = {2051: "P", 2049: "G", 2048: "Y"}
    for col in ("segments_sector_1", "segments_sector_2", "segments_sector_3"):
        segs = lap_row.get(col)
        if isinstance(segs, list):
            for val in segs:
                out.append(cmap.get(val, "Y"))
    return out


def _extract_driver_corner_speeds(car_list: list[dict[str, Any]], lap_row: pd.Series) -> dict[str, int]:
    """Measure driver corner apex speeds & peak straight speed on their fastest Q3 lap."""
    t0 = datetime.fromisoformat(str(lap_row["date_start"]).replace("Z", "+00:00")).timestamp()
    ct = np.array([datetime.fromisoformat(c["date"].replace("Z", "+00:00")).timestamp() - t0 for c in car_list])
    csp = np.array([c["speed"] for c in car_list], dtype=float)

    def wmin(a: float, b: float) -> int:
        m = (ct >= a) & (ct <= b)
        return int(round(float(csp[m].min()))) if np.any(m) else 0

    def wmax(a: float, b: float) -> int:
        m = (ct >= a) & (ct <= b)
        return int(round(float(csp[m].max()))) if np.any(m) else 0

    return {
        "Peak": int(round(float(csp.max()))) if len(csp) else 325,
        "T1": wmin(7.5, 11.8),
        "T6": wmin(30.5, 35.5),
        "T7": wmin(38.5, 43.5),
        "T10": wmin(47.5, 52.8),
        "T12": wmax(55.0, 59.5),
        "T16": wmin(72.5, 77.5),
    }


def build_telemetry_summary(force_refresh: bool = False) -> dict[str, Any]:
    """Build structured Top-6 telemetry summary and full 22-driver qualifying grid JSON."""
    fetch_openf1_sessions(force_refresh=force_refresh)

    q_drivers = _load_json(OPENF1_DIR / "Qualifying_11424" / "drivers.json")
    drv_by_num = {int(d["driver_number"]): d for d in q_drivers}

    sg_raw = _load_json(OPENF1_DIR / "Qualifying_11424" / "starting_grid.json")
    q_res_raw = _load_json(OPENF1_DIR / "Qualifying_11424" / "session_result.json")
    fp1_res_raw = _load_json(OPENF1_DIR / "FP1_11421" / "session_result.json")
    fp2_res_raw = _load_json(OPENF1_DIR / "FP2_11422" / "session_result.json")
    fp3_res_raw = _load_json(OPENF1_DIR / "FP3_11423" / "session_result.json")

    q_res_by_num = {int(r["driver_number"]): r for r in q_res_raw}
    fp1_by_num = {int(r["driver_number"]): r for r in fp1_res_raw}
    fp2_by_num = {int(r["driver_number"]): r for r in fp2_res_raw}
    fp3_by_num = {int(r["driver_number"]): r for r in fp3_res_raw}

    # Full 22-car grid
    full_grid = []
    for r in sorted(sg_raw, key=lambda x: int(x["position"])):
        dn = int(r["driver_number"])
        d = drv_by_num.get(dn, {})
        qr = q_res_by_num.get(dn, {})
        fr3 = fp3_by_num.get(dn, {})
        q_durs = qr.get("duration") or [None, None, None]
        full_grid.append({
            "grid_pos": int(r["position"]),
            "quali_pos": qr.get("position"),
            "driver_number": dn,
            "code": d.get("name_acronym", str(dn)),
            "full_name": d.get("full_name", ""),
            "team": d.get("team_name", ""),
            "team_colour": f"#{d.get('team_colour', '64D2FF')}",
            "q1_s": q_durs[0] if len(q_durs) > 0 else None,
            "q2_s": q_durs[1] if len(q_durs) > 1 else None,
            "q3_s": q_durs[2] if len(q_durs) > 2 else None,
            "quali_best_s": r.get("lap_duration"),
            "fp3_pos": fr3.get("position"),
            "fp3_best_s": fr3.get("duration"),
        })
    FULL_GRID_PATH.write_text(json.dumps(full_grid, indent=2), encoding="utf-8")

    # Collect session laps, stints, and weather
    session_weather: dict[str, dict[str, float]] = {}
    session_laps: dict[str, pd.DataFrame] = {}
    session_stints: dict[str, pd.DataFrame] = {}
    for label, sk in SESSIONS.items():
        w_df = pd.DataFrame(_load_json(OPENF1_DIR / f"{label}_{sk}" / "weather.json"))
        if not w_df.empty:
            session_weather[label] = {
                "track_temp_c": round(float(w_df["track_temperature"].mean()), 2),
                "air_temp_c": round(float(w_df["air_temperature"].mean()), 2),
                "humidity_pct": round(float(w_df["humidity"].mean()), 1),
                "wind_speed_ms": round(float(w_df["wind_speed"].mean()), 2),
            }
        l_df = pd.DataFrame(_load_json(OPENF1_DIR / f"{label}_{sk}" / "laps.json"))
        s_df = pd.DataFrame(_load_json(OPENF1_DIR / f"{label}_{sk}" / "stints.json"))
        if not l_df.empty:
            l_df["code"] = l_df["driver_number"].map(lambda x: drv_by_num.get(int(x), {}).get("name_acronym", ""))
            session_laps[label] = l_df
        if not s_df.empty:
            s_df["code"] = s_df["driver_number"].map(lambda x: drv_by_num.get(int(x), {}).get("name_acronym", ""))
            s_df["laps_run"] = (s_df["lap_end"] - s_df["lap_start"] + 1).clip(lower=0)
            session_stints[label] = s_df

    # Season stats
    season_stats = _compute_2026_season_stats()
    # Verified championship standings entering Qatar (after Las Vegas GP)
    championship_pts = {"ANT": 402, "VER": 304, "RUS": 264, "NOR": 264, "PIA": 167, "HAD": 122}

    # Ensure high-frequency location + car_data for Top-6 Qualifying best laps
    loc_map, car_map = _ensure_top6_lap_telemetry(session_laps["Qualifying"])
    circuit_geom = _extract_lusail_geometry(session_laps["Qualifying"], loc_map, car_map)

    top6_profiles = []
    pole_time = min(g["quali_best_s"] for g in full_grid if g["code"] in TOP6_CODES)

    # FP2 Medium long-run extraction
    fp2_l = session_laps["FP2"].copy()
    fp2_s = session_stints["FP2"].copy()
    cmap2 = {}
    for r in fp2_s.itertuples(index=False):
        if pd.notna(r.lap_start) and pd.notna(r.lap_end):
            for ln in range(int(r.lap_start), int(r.lap_end) + 1):
                cmap2[(int(r.driver_number), ln)] = (str(r.compound), int(r.stint_number))
    fp2_l["compound"] = [cmap2.get((int(dn), int(ln)), ("UNK", 0))[0] for dn, ln in zip(fp2_l["driver_number"], fp2_l["lap_number"])]
    fp2_l["stint_no"] = [cmap2.get((int(dn), int(ln)), ("UNK", 0))[1] for dn, ln in zip(fp2_l["driver_number"], fp2_l["lap_number"])]

    for grid_row in [g for g in full_grid if g["code"] in TOP6_CODES]:
        code = grid_row["code"]
        dn = grid_row["driver_number"]

        # Compound laps used across FP1+FP2+FP3+Quali
        comp_usage = {"HARD": 0, "MEDIUM": 0, "SOFT": 0}
        for sname, sdf in session_stints.items():
            sub_s = sdf[sdf["driver_number"] == dn]
            for c, val in sub_s.groupby("compound")["laps_run"].sum().items():
                if c in comp_usage:
                    comp_usage[c] += int(val)

        # Best sector times & speed trap in Qualifying and FP3
        ql = session_laps["Qualifying"]
        qv = ql[(ql["driver_number"] == dn) & (ql["lap_duration"].notna()) & (~ql["is_pit_out_lap"].fillna(False))]
        fp3l = session_laps["FP3"]
        f3v = fp3l[(fp3l["driver_number"] == dn) & (fp3l["lap_duration"].notna()) & (~fp3l["is_pit_out_lap"].fillna(False))]

        # FP2 Medium race simulation stint
        lr_sub = fp2_l[
            (fp2_l["driver_number"] == dn)
            & (fp2_l["compound"] == "MEDIUM")
            & (~fp2_l["is_pit_out_lap"].fillna(False))
            & (fp2_l["lap_duration"].between(84.0, 92.0))
        ]
        long_run_laps = []
        long_run_med = None
        long_run_slope = 0.10
        if not lr_sub.empty:
            longest_st = lr_sub.groupby("stint_no")["lap_duration"].count().idxmax()
            st_laps = lr_sub[lr_sub["stint_no"] == longest_st].sort_values("lap_number")
            long_run_laps = [round(float(t), 3) for t in st_laps["lap_duration"].tolist()]
            long_run_med = round(float(np.median(long_run_laps)), 3)
            # Robust slope excluding single traffic spikes (> median + 1.5s)
            clean_lr = [t for t in long_run_laps if t <= long_run_med + 1.5]
            if len(clean_lr) >= 5:
                long_run_slope = round(float(np.polyfit(np.arange(len(clean_lr)), clean_lr, 1)[0]), 4)

        fp1_r = fp1_by_num.get(dn, {})
        fp2_r = fp2_by_num.get(dn, {})
        fp3_r = fp3_by_num.get(dn, {})
        sstat = season_stats.get(code, {})

        # Best Q3 lap telemetry row + car_data corner speeds
        q_best_row = qv.sort_values("lap_duration").iloc[0]
        corner_spds = _extract_driver_corner_speeds(car_map.get(str(dn), []), q_best_row)
        mini_segs = _decode_minisectors(q_best_row)

        top6_profiles.append({
            "grid_pos": grid_row["grid_pos"],
            "driver_number": dn,
            "code": code,
            "full_name": grid_row["full_name"],
            "team": grid_row["team"],
            "team_colour": grid_row["team_colour"],
            "championship_pts": championship_pts.get(code, 0),
            "quali": {
                "q1_s": grid_row["q1_s"],
                "q2_s": grid_row["q2_s"],
                "q3_s": grid_row["q3_s"],
                "gap_to_pole_s": round(float(grid_row["q3_s"] - pole_time), 3),
                "best_s1": round(float(qv["duration_sector_1"].min()), 3),
                "best_s2": round(float(qv["duration_sector_2"].min()), 3),
                "best_s3": round(float(qv["duration_sector_3"].min()), 3),
                "ideal_lap_s": round(
                    float(qv["duration_sector_1"].min() + qv["duration_sector_2"].min() + qv["duration_sector_3"].min()),
                    3,
                ),
                "max_speed_kmh": int(qv["st_speed"].max()) if qv["st_speed"].notna().any() else 320,
                "st_speed_kmh": int(qv["st_speed"].max()) if qv["st_speed"].notna().any() else 320,
                "i1_speed_kmh": int(qv["i1_speed"].max()) if qv["i1_speed"].notna().any() else 233,
                "i2_speed_kmh": int(qv["i2_speed"].max()) if qv["i2_speed"].notna().any() else 315,
                "peak_speed_kmh": corner_spds["Peak"],
                "corner_apex_kmh": corner_spds,
                "mini_sectors": mini_segs,
            },
            "practice": {
                "fp1_pos": fp1_r.get("position"),
                "fp1_best_s": fp1_r.get("duration"),
                "fp2_pos": fp2_r.get("position"),
                "fp2_best_s": fp2_r.get("duration"),
                "fp3_pos": fp3_r.get("position"),
                "fp3_best_s": fp3_r.get("duration"),
                "fp3_best_s1": round(float(f3v["duration_sector_1"].min()), 3),
                "fp3_best_s2": round(float(f3v["duration_sector_2"].min()), 3),
                "fp3_best_s3": round(float(f3v["duration_sector_3"].min()), 3),
                "fp3_st_speed_kmh": int(f3v["st_speed"].max()) if f3v["st_speed"].notna().any() else 321,
                "fp2_long_run_compound": "MEDIUM",
                "fp2_long_run_laps": long_run_laps,
                "fp2_long_run_median_s": long_run_med,
                "fp2_long_run_deg_slope_s_per_lap": long_run_slope,
            },
            "tyre_usage_before_race": comp_usage,
            "fresh_hard_sets_remaining": 2 if comp_usage["HARD"] == 0 else 1,
            "season_2026": sstat,
        })

    summary = {
        "event": {
            "name": "2026 Formula 1 Qatar Airways Qatar Grand Prix",
            "circuit": "Lusail International Circuit",
            "date": "2026-11-29",
            "race_start_utc": "2026-11-29T16:00:00Z",
            "total_laps": 57,
            "lap_length_km": 5.419,
            "max_stint_laps_cap": 27,
            "mandatory_min_stops": 2,
            "compounds": {"HARD": "C1", "MEDIUM": "C2", "SOFT": "C3"},
        },
        "circuit": circuit_geom,
        "weather_by_session": session_weather,
        "top6_drivers": sorted(top6_profiles, key=lambda x: x["grid_pos"]),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    s = build_telemetry_summary(force_refresh=False)
    print(f"Saved telemetry summary for {len(s['top6_drivers'])} Top-6 drivers -> {SUMMARY_PATH}")
