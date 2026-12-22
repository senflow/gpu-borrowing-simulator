"""Run reproducibility, accounting, recall and out-of-window validation."""

import json
from pathlib import Path
from statistics import median

from model import DEFAULT, HOT, REP, WINDOWS, LendingPool, rows, run, simulate


def compact(r):
    return {k: v for k, v in r.items() if k not in ("requests", "history", "leases")}


def check_configuration():
    invalid = [
        ({"demand_mode": "unknown"}, None, "未知集群需求模式"),
        ({"cluster": True, "pd": True, "cards": 3}, None, "缺 1 张"),
        (
            {"cluster": True, "pd": True, "hot": 2, "cold": 1, "cards": 5},
            None,
            "需要 6 张",
        ),
        ({"pd": True, "cards": 4}, None, "多副本独占"),
        ({"cards": 2}, ["elastic"], "按需加卡"),
        ({"cluster": True}, ["exclusive"], "不支持"),
        ({"cluster": True, "loan": 22}, None, "超过 B"),
        ({"pool_a": 4}, None, "KV 池"),
        ({"cluster": True, "gpu": "A100", "memory": 40}, None, "冲突"),
        ({"seconds": 301}, None, "最长"),
        ({"pdd": True}, None, "未知配置"),
    ]
    for config, modes, message in invalid:
        try:
            simulate(config, modes)
        except ValueError as error:
            assert message in str(error), str(error)
        else:
            raise AssertionError(config)
    for hot, cold in [(1, 1), (2, 1), (1, 2)]:
        total = 2 * (hot + cold)
        report = simulate(
            {
                "cluster": True,
                "pd": True,
                "hot": hot,
                "cold": cold,
                "cards": total // 2,
                "nodes": 2,
            }
        )
        assert report["config"]["pd"] is True
        for case in report["results"]:
            assert case["rented"] == 1 and case["accepted"] == 0 and case["link_s"] > 0
            assert {
                s[k] for s in case["services"] for k in ("prefill_gpu", "gpu")
            } == set(range(total))
            assert (
                abs(sum(s["cost"] for s in case["services"]) - case["revenue"]) < 1e-8
            )
    assert len(simulate({"pd": True, "cards": 5})["results"]) == 8


def check_placement():
    pool = LendingPool(DEFAULT, [1, 3, 5])
    assert pool.choose(0, 0.5, 1.75, 1.75, 0, []) == -1
    pool.adjust(0, 1.9, 1)
    pool.free_at[1] = 1
    assert pool.choose(0, 0.5, 0.1, 1.75, 0, []) == 2
    assert pool.choose(0, 3, 0.1, 1.75, 0, []) is None
    cfg = {
        "cluster": True,
        "trace": "synthetic",
        "gpu": "A100",
        "hot": 1,
        "cold": 3,
        "cards": 8,
        "pd": True,
        "qps_a": 0.2,
        "loan": 20,
        "reserve": 10,
        "pricing": "fixed",
        "commission": 0.1,
    }
    case = simulate(cfg, ["static"])["results"][0]
    assert all(s["received"] > 0 for s in case["services"][1:])
    assert 0 < case["A"]["loans"] < case["A"]["arrivals"]
    assert sum(s["received"] for s in case["services"]) == case["A"]["loans"]
    assert abs(case["fee"] - 1.1) < 1e-8
    for pricing in ("fixed", "usage"):
        report = simulate(dict(cfg, hot=3, cold=1, loan=2, pricing=pricing), ["static"])
        result = report["results"][0]
        assert 0 < result["partition_peak_gib"][1] <= 2 + 1e-8
        assert len({r["service"] for r in result["requests"] if r.get("borrowed")}) > 1
        assert (
            abs(sum(s["cost"] for s in result["services"]) - result["revenue"]) < 1e-8
        )


def check():
    check_placement()
    check_configuration()
    for hot, cold in ((3, 2), (1, 3), (2, 2)):
        for pricing in ("fixed", "usage"):
            check_config = {
                "cluster": True,
                "hot": hot,
                "cold": cold,
                "cards": 3,
                "nodes": 2,
                "pricing": pricing,
            }
            for case in simulate(check_config)["results"]:
                assert len(case["services"]) == hot + cold
                assert len({r["id"] for r in case["requests"]}) == 23
                assert sum(s["arrivals"] for s in case["services"]) == 23
                assert (
                    abs(
                        sum(s["cost"] for s in case["services"])
                        + case["external"]
                        - case["revenue"]
                    )
                    < 1e-8
                )
                assert case["rented"] <= 1.000001
    profile = simulate({"cluster": True, "gpu": "A100"}, ["single"])["config"]
    assert (profile["pool_a"], profile["pool_b"]) == (44.48, 66.25)
    assert profile["cpu_a"] != profile["cpu_b"]
    results = {}
    for trace in WINDOWS:
        report = simulate({"trace": trace})
        cases = report["results"]
        data = HOT / "gpu/requests.csv" if trace == "2700" else REP / "requests.csv"
        measured = [r for r in rows(data) if r.get("window", "w2700") == "w" + trace]
        paired = {}
        for mode, label in [("single", "local"), ("time", "borrow2")]:
            result = next(r for r in cases if r["mode"] == mode)
            real = {r["rid"]: r for r in measured if r.get("mode", r["case"]) == label}
            assert len(real) == len(result["requests"])
            paired[mode] = {}
            for role in "AB":
                group = [x for x in result["requests"] if x["role"] == role]
                for x in group:
                    y = real[x["id"]]
                    assert (x["t"], x["inp"], x["out"]) == (
                        float(y["scheduled_s"]),
                        int(y["input_tokens"]),
                        int(y["output_target"]),
                    )
                errors = {}
                for metric in ("ttft", "tpot"):
                    delta = [
                        abs(x[metric] - float(real[x["id"]][metric + "_s"]))
                        for x in group
                        if x["finish"]
                        and x[metric] is not None
                        and real[x["id"]]["completed_330"] == "True"
                        and real[x["id"]][metric + "_s"]
                    ]
                    errors[metric] = {
                        "n": len(delta),
                        "median_absolute_error_s": median(delta) if delta else None,
                    }
                paired[mode][role] = dict(
                    measured=sum(
                        real[x["id"]]["completed_330"] == "True" for x in group
                    ),
                    simulated=result[role]["completed"],
                    **errors,
                )
        results[trace] = {
            "baseline": report["baseline"],
            "comparison": paired,
            "cases": list(map(compact, cases)),
        }
    assert simulate({"trace": "3600"}) == simulate({"trace": "3600"})
    cfg = {
        "cluster": True,
        "gpu": "A100",
        "cards": 10,
        "pd": True,
        "hot": 1,
        "cold": 3,
        "loan": 20,
        "penalty": 0.01,
    }
    saturated = simulate(cfg, ["single", "static"])["results"]
    idle = simulate(dict(cfg, demand_mode="none"), ["single", "static"])["results"]
    for full, empty in zip(saturated, idle, strict=True):
        assert (full["main_gpus"], full["other_gpus"]) == (8, 2)
        assert not full["leases"] and full["rented"] == 1
        assert abs(full["external"] - full["main_revenue"] / 4) < 1e-9
        assert abs(full["util"] - full["main_util"]) < 1e-9
        assert empty["external"] == 0 and empty["rented"] == 0.8
        assert abs(empty["util"] - full["util"] * 0.8) < 1e-9
        assert full["requests"] == empty["requests"]
        assert full["main_revenue"] == empty["revenue"]
    elastic = simulate({"trace": "2700"}, ["elastic"])["results"][0]
    assert 2 < elastic["main_gpus"] < 3
    assert (
        abs(elastic["revenue"] * elastic["main_gpus"] - 4 * elastic["main_revenue"])
        < 1e-8
    )
    zero = simulate({"loan": 0, "demand_mode": "none"}, ["single", "time"])
    assert zero["results"][0]["requests"] == zero["results"][1]["requests"]
    assert all(r["external"] == r["fee"] == 0 for r in zero["results"])
    stream = [
        (0, "A", 0, 3000, 20, 2048),
        (0.01, "A", 1, 3000, 200, 2048),
        (2, "B", 0, 4000, 25, 1024),
    ]
    for policy in ("drain", "migrate", "preempt"):
        result = run(
            dict(DEFAULT, pool_a=1, pool_b=1, reserve=0, recall=policy), "time", stream
        )
        assert result["recalls"] == 1 and result["pending"] == 0
        assert (result["requests"][1]["status"] == "preempted") == (policy == "preempt")
    for trace in ("azure", "thinking", "synthetic"):
        simulate({"trace": trace, "quantum": 4, "cards": 6, "pd": True})
    for demand in (0, 1, 4):
        for seed in (11, 22, 33):
            report = simulate(
                {
                    "trace": "3600",
                    "demand_mode": "limited",
                    "demand": demand,
                    "seed": seed,
                },
                ["single", "exclusive", "elastic", "time"],
            )
            results[f"demand-{demand}-{seed}"] = [compact(r) for r in report["results"]]
            for r in report["results"]:
                assert 0 <= r["rented"] <= 1.000001
                assert (
                    abs(r["revenue"] - r["external"] - r["A"]["cost"] - r["B"]["cost"])
                    < 1e-8
                )
    for pricing in ("fixed", "usage", "dynamic", "risk"):
        report = simulate(
            {
                "trace": "3600",
                "demand_mode": "limited",
                "demand": 4,
                "pricing": pricing,
            },
            ["single", "exclusive", "elastic", "time", "space"],
        )
        results["pricing-" + pricing] = [compact(r) for r in report["results"]]
    Path(__file__).with_name("validation.json").write_text(
        json.dumps(results, indent=2, allow_nan=False)
    )
    print(
        "PASS",
        {k: v["comparison"]["time"]["A"] for k, v in results.items() if k in WINDOWS},
    )


if __name__ == "__main__":
    check()
