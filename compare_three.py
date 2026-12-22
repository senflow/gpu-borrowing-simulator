"""Replay two Bailian windows and the saved eight-card scenario."""

import json
from pathlib import Path

from model import simulate

root = Path(__file__).resolve().parent
cases = {
    "3600": {"trace": "3600"},
    "2700": {"trace": "2700"},
    "A100": json.loads((root / "idle-first-replay.json").read_text())["config"],
}
report = {}
for name, cfg in cases.items():
    cfg = {**cfg, "demand_mode": "saturated"}
    modes = ["single", "time", "static", "memory"]
    if name != "A100":
        modes.insert(1, "exclusive")
    result = simulate(cfg, modes)
    rows = []
    for r in result["results"]:
        a, b = r["A"], r["B"]
        row = {
            k: r[k]
            for k in (
                "mode",
                "A",
                "B",
                "fee",
                "revenue",
                "util",
                "external",
                "link_s",
                "passes",
                "demand_mode",
                "main_revenue",
                "main_gpus",
                "other_gpus",
                "main_util",
                "main_good_tokens_per_gpu_s",
                "revenue_per_gpu",
                "profit_per_gpu",
                "profit",
                "rented",
            )
        }
        rows.append(row)
        print(
            name,
            r["mode"],
            a["loans"],
            a["completed"],
            a["good"],
            a["arrivals"],
            b["good"],
            b["arrivals"],
            *[
                round(x, 4)
                for x in (
                    a["ttft95"],
                    a["tpot95"] * 1000,
                    a["cost"],
                    b["cost"],
                    r["revenue"],
                    r["util"] * 100,
                    r["external"],
                    r["link_s"],
                )
            ],
        )
    report[name] = {"config": result["config"], "rows": rows}
    if name == "3600":
        sensitivity = {}
        for demand_mode in ("saturated", "limited", "none"):
            comparison = simulate(
                {**cfg, "demand_mode": demand_mode}, ["exclusive", "time"]
            )
            sensitivity[demand_mode] = [
                {
                    key: item[key]
                    for key in (
                        "mode",
                        "main_gpus",
                        "other_gpus",
                        "revenue",
                        "external",
                        "util",
                        "rented",
                        "profit",
                    )
                }
                for item in comparison["results"]
            ]
        report[name]["sensitivity"] = sensitivity
(root / "three-results.json").write_text(
    json.dumps(report, indent=2, ensure_ascii=False) + "\n"
)
