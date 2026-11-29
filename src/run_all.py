"""End-to-end pipeline: collect Qatar GP telemetry, run 2,000,000 Monte Carlo races, and export JS data bundle."""
from __future__ import annotations

import json
from pathlib import Path

from collect_data import FULL_GRID_PATH, build_telemetry_summary
from monte_carlo_winner import build_driver_models, run_coupled_monte_carlo, save_outputs

ROOT_DIR = Path(__file__).resolve().parents[1]
SIM_RESULTS_PATH = ROOT_DIR / "data" / "qatar_2026_simulation_results.json"
JS_BUNDLE_PATH = ROOT_DIR / "data" / "simulation_data.js"


def main(force_refresh: bool = False, n_sims: int = 2000000) -> None:
    summary = build_telemetry_summary(force_refresh=force_refresh)
    models = build_driver_models(summary)
    sim_out = run_coupled_monte_carlo(models, n_sims=n_sims)
    save_outputs(summary, sim_out)

    combined = json.loads(SIM_RESULTS_PATH.read_text(encoding="utf-8"))
    combined["full_grid"] = json.loads(FULL_GRID_PATH.read_text(encoding="utf-8"))
    js_payload = "window.QATAR_SIM_DATA = " + json.dumps(combined, separators=(",", ":")) + ";\n"
    JS_BUNDLE_PATH.write_text(js_payload, encoding="utf-8")
    print(f"Pipeline complete: {n_sims:,} sims -> winner={sim_out['predicted_winner']} | exported {JS_BUNDLE_PATH}")


if __name__ == "__main__":
    main(force_refresh=False, n_sims=2000000)
