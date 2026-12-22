"""Local trace-driven inference and rental simulation. Time in seconds, memory in GiB."""

import csv
import heapq
import json
import math
import random
from collections import Counter, deque
from pathlib import Path

NOTES = Path(__file__).resolve().parent / "data"
HOT = NOTES / "bailian-hot-cold-5min"
REP = HOT / "replication-20261209"
WINDOWS = ["2700", "3600", "5100", "6600"]
MODES = ["single", "exclusive", "elastic", "static", "time", "space", "memory", "guard"]
DEFAULT = {
    "trace": "2700",
    "cluster": False,
    "hot": 1,
    "cold": 1,
    "seed": 11,
    "seconds": 300,
    "drain": 30,
    "sample": 0.005,
    "nodes": 1,
    "cards": 4,
    "cores": 16,
    "cpu_us": 1,
    "gpu": "V100",
    "speed": 1,
    "memory": 31.73,
    "pool_a": 1.751,
    "pool_b": 23.433,
    "replicas": 2,
    "batch": 8,
    "chunk": 256,
    "quantum": 1,
    "pd": False,
    "link": 24,
    "latency": 10,
    "network": 6,
    "overlap": 0,
    "share": 0.25,
    "loan": 2,
    "reserve": 2,
    "recall": "drain",
    "pricing": "usage",
    "price": 10,
    "commission": 0.25,
    "memory_rate": 0.1,
    "compute_rate": 6,
    "traffic_rate": 0.0001,
    "fixed": 4,
    "demand_mode": "saturated",
    "demand": 1,
    "duration": 120,
    "wait": 30,
    "external_busy": 0.6,
    "power": 0.25,
    "idle": 0.06,
    "electricity": 0.8,
    "depreciation": 1,
    "penalty": 0,
    "ttft": 6,
    "tpot": 0.1,
    "gap": 0.3,
    "e2e": 180,
    "target": 0.95,
    "qps_a": 0.15,
    "qps_b": 0.04,
    "model_a": "14B",
    "model_b": "3B",
}
# weight GiB, KV KiB/token, layers, hidden width, prefill seconds/token, decode step
MODELS = {
    "3B": (5.75, 36, 36, 2048, 0.000202, 0.0425),
    "7B": (14.2, 56, 28, 3584, 0.00032, 0.05),
    "14B": (27.52, 192, 48, 5120, 0.000509, 0.06217),
    "32B": (61, 256, 64, 5120, 0.001, 0.12),
}


# Effective simulation presets, not measured device specifications.
PRESETS = {
    "V100": {"memory": 31.73, "speed": 1, "link": 24, "network": 6, "cpu": 1},
    "A100": {"memory": 80, "speed": 2, "link": 100, "network": 12, "cpu": 0.8},
    "H100": {"memory": 80, "speed": 3.5, "link": 200, "network": 24, "cpu": 0.65},
}
CPU_FACTORS = {"3B": 0.85, "7B": 0.95, "14B": 1, "32B": 1.2}


def configure(c):
    preset = PRESETS.get(c["gpu"])
    if not preset and c["gpu"] != "Custom":
        raise ValueError("未知 GPU")
    if preset:
        for key in ("memory", "speed", "link", "network"):
            c[key] = preset[key]
    for role in ("a", "b"):
        model = c["model_" + role]
        weight = MODELS[model][0]
        pool = math.floor((0.9 * c["memory"] - weight) * 100) / 100
        if c["gpu"] == "V100":
            pool = {"14B": 1.751, "3B": 23.433}.get(model, pool)
        if pool <= 0:
            raise ValueError(
                f"{model} 权重超过单卡 90% 显存预算，请选择更小模型或更大显存"
            )
        c["pool_" + role] = pool
        c["cpu_" + role] = round(
            (preset["cpu"] if preset else c["cpu_us"]) * CPU_FACTORS[model], 4
        )
    if c["pricing"] == "fixed":
        c["traffic_rate"] = 0


def rows(path):
    with path.open() as f:
        yield from csv.DictReader(f)


def requests(c):
    rng = random.Random(c["seed"])
    trace = c["trace"]
    if trace in WINDOWS or trace == "thinking":
        folder = HOT if trace == "2700" else REP / "windows" / ("w" + trace)
        if trace == "thinking":
            folder = (
                NOTES / "bailian-online-gpu-20261208/final-evidence/holdout-manifest"
            )

        def read(name):
            return [
                json.loads(line) for line in (folder / name).read_text().splitlines()
            ]

        goals = {(r["role"], r["id"]): r["output"] for r in read("targets.jsonl")}
        for r in read("arrivals.jsonl"):
            key = r["role"], r["id"]
            if r["t"] < c["seconds"]:
                yield (
                    r["t"],
                    *key,
                    r["input"],
                    goals[key],
                    r.get("public_max_new_tokens", 0),
                )
    elif trace == "azure":
        for role, kind in zip("AB", ["conv", "code"]):
            for r in rows(
                NOTES / f"borrowing-scope-20261203/azure/{kind}_first30min.csv"
            ):
                t = float(r["arrival_s"])
                if t >= c["seconds"]:
                    break
                if rng.random() < c["sample"]:
                    yield (
                        t,
                        role,
                        int(r["source_row"]),
                        int(r["input_tokens"]),
                        int(r["output_tokens"]),
                        0,
                    )
    elif trace == "synthetic":
        for role in "AB":
            rate = c["qps_" + role.lower()]
            t = 0
            for i in range(100001):
                if not rate:
                    break
                t += rng.expovariate(rate)
                if t >= c["seconds"]:
                    break
                yield t, role, i, rng.randint(128, 6000), rng.randint(16, 1024), 1024
            else:
                raise ValueError("请求过多")
    else:
        raise ValueError("未知数据集")


def percentile(values, p):
    values = sorted(x for x in values if x is not None)
    return values[math.ceil(p * len(values)) - 1] if values else None


def external(c, slots, end):
    """Identical offered jobs across policies. FIFO with finite patience."""
    if c["demand_mode"] != "limited":
        return []
    rng = random.Random(c["seed"] + 91)
    free = [0.0] * slots
    leases = []
    t = 0
    rate = c["demand"] / c["duration"]
    while rate:
        t += rng.expovariate(rate)
        if t >= c["seconds"]:
            break
        duration = rng.expovariate(1 / c["duration"])
        start = max(t, free[0]) if free else end
        stop = min(end, start + duration)
        accepted = start < end and start - t <= c["wait"]
        if accepted:
            heapq.heapreplace(free, stop)
        leases.append(
            {
                "arrival": t,
                "start": start if accepted else None,
                "seconds": stop - start if accepted else 0,
            }
        )
    return leases


class LendingPool:
    """One isolated KV/compute partition per eligible cold decode device."""

    def __init__(self, c, devices):
        self.capacity = c["loan"]
        self.share = c["share"]
        self.batch = c["batch"]
        self.step = MODELS[c["model_a"]][5] / c["speed"]
        self.devices = devices
        self.waiters = {}
        self.used = [0.0] * len(devices)
        self.count = [0] * len(devices)
        self.free_at = [0.0] * len(devices)
        self.peak = [0.0] * len(devices)

    def choose(self, now, need, local_free, local_capacity, local_busy, active):
        # Score projected free KV and effective compute on common scales.
        # Every active hot request retains its FFN on its original device.
        scale = max(local_capacity, self.capacity)
        local_load = sum(0.75 if r["remote"] else 1 for r in active)
        candidates = []

        def consider(index, free, compute, busy):
            if free + 1e-9 < need:
                return
            memory = max(0, free - need) / scale
            spare = max(0, compute) * self.step / (self.step + max(0, busy - now))
            candidates.append((min(memory, spare), memory + spare, index == -1, -index))

        consider(-1, local_free, 1 - (local_load + 1) / self.batch, local_busy)
        for j in range(len(self.devices)):
            consider(
                j,
                self.capacity - self.used[j],
                self.share - 0.25 * (self.count[j] + 1) / self.batch,
                self.free_at[j],
            )
        if not candidates:
            return None
        return -max(candidates)[3]

    def adjust(self, j, amount, count=0):
        self.used[j] += amount
        self.count[j] += count
        self.peak[j] = max(self.peak[j], self.used[j])
        assert -1e-7 <= self.used[j] <= self.capacity + 1e-7 and self.count[j] >= 0


def drive(engines, pool=None):
    """Merge service queues, waking blocked borrowers on a shared KV release."""
    pending = []
    results = [None] * len(engines)
    due = {}

    def schedule(i, time):
        if i not in due or time < due[i]:
            due[i] = time
            heapq.heappush(pending, (time, i))

    def advance(i):
        try:
            schedule(i, next(engines[i]))
        except StopIteration as done:
            results[i] = done.value

    if pool:
        pool.schedule = schedule
    for i in range(len(engines)):
        advance(i)
    while pending:
        time, i = heapq.heappop(pending)
        if due.get(i) == time:
            del due[i]
            advance(i)
    return results


def run(c, mode, stream, *, devices=None, arrival_times=None):
    pool = LendingPool(c, [1]) if mode == "static" and c["loan"] else None
    return drive(
        [
            events_for(
                c, mode, stream, devices=devices, arrival_times=arrival_times, pool=pool
            )
        ],
        pool,
    )[0]


def events_for(
    c, mode, stream, *, devices=None, arrival_times=None, pool=None, engine_id=0
):
    end = c["seconds"] + c["drain"]
    n = c["nodes"] * c["cards"]
    na = c["replicas"] if mode == "exclusive" else 1
    pd = int(c["pd"])
    owned = na + 1 + 2 * pd
    if owned > n:
        raise ValueError("GPU 不足，独占副本和两套独立 P 卡需要更多 GPU")
    models = [MODELS[c["model_a"]]] * na + [MODELS[c["model_b"]]]
    cap = [
        min(c["pool_b" if i == na else "pool_a"], c["memory"] - m[0] - 1)
        for i, m in enumerate(models)
    ]
    if min(cap) <= 0:
        raise ValueError("权重和工作区超出显存")
    b = na
    limit = min(c["loan"], max(0, cap[b] - c["reserve"]))
    partition = mode in ("space", "static") and limit > 0
    if partition:
        cap[b] -= limit
    busy = [0.0] * n
    link_free = part_free = 0.0
    active = [[] for _ in models]
    queues = {k: deque() for k in "AB"}
    used = [0.0] * len(models)
    scheduled = set()
    events = []
    log = []
    sequence = 0

    def add(t, kind, data):
        nonlocal sequence
        sequence += 1
        heapq.heappush(events, (t, sequence, kind, data))

    cpu = [0.0] * (c["cores"] * c["nodes"])
    for t, role, idx, inp, out, bound in stream:
        ready = (
            arrival_times[role, idx]
            if arrival_times is not None
            else max(t, cpu[0]) + inp * c["cpu_us"] / 1e6
        )
        heapq.heapreplace(cpu, ready)
        r = {
            "id": f"{role}:{idx}",
            "role": role,
            "t": t,
            "inp": inp,
            "out": out,
            "bound": bound,
            "pre": inp,
            "done": 0,
            "first": None,
            "last": None,
            "finish": None,
            "gap": 0,
            "remote": False,
            "loan_s": 0.0,
            "gib_s": 0.0,
            "compute_s": 0.0,
            "gb": 0.0,
            "recall": None,
            "recall_s": None,
            "fee": 0.0,
            "status": "waiting",
        }
        log.append(r)
        add(ready, "arrival", r)
    remote = work = kv_area = link_time = 0.0
    now = prev = 0.0
    history = []
    elastic_start = None
    elastic_gpu = na + 1

    def size(i, tokens):
        return math.ceil(tokens / 16) * 16 * models[i][1] / 1048576

    def wake(i, t):
        if active[i] and i not in scheduled:
            scheduled.add(i)
            add(t, "step", i)

    def release(r):
        nonlocal remote
        if r["remote"]:
            remote -= r["mem"]
            if pool:
                pool.adjust(r["lender"], -r["mem"], -1)
                for other, enqueue in pool.waiters.items():
                    if other != engine_id:
                        enqueue(now, "retry", None)
                        pool.schedule(other, now)
                pool.waiters.clear()
        else:
            used[r["gpu"]] -= r["mem"]

    def transfer(r, start, gb, calls=1, dest=b, source=None):
        nonlocal link_free, link_time
        src = r["gpu"] if source is None else source
        if devices is not None:
            src, dest = devices[src], devices[dest]
        if pool and r["remote"]:
            dest = pool.devices[r["lender"]]
        bw = c["link"] if src // c["cards"] == dest // c["cards"] else c["network"]
        duration = gb / bw + calls * c["latency"] / 1e6
        begin = max(start, link_free)
        link_free = begin + duration
        fraction = max(0, min(end, link_free) - begin) / duration if duration else 0
        link_time += duration * fraction
        if r["remote"]:
            r["gb"] += gb * fraction
        return link_free

    def admit(role):
        nonlocal remote, elastic_start
        q = queues[role]
        while q:
            r = q[0]
            ids = [b] if role == "B" else list(range(na))
            if role == "A" and elastic_start is not None:
                ids.append(elastic_gpu)
            ids.sort(key=lambda i: (len(active[i]), used[i]))
            need = size(ids[0], r["inp"] + max(1, r["bound"]))
            dest = next(
                (
                    i
                    for i in ids
                    if len(active[i]) < c["batch"]
                    and used[i] + need + (remote if i == b and not partition else 0)
                    <= cap[i] + 1e-9
                ),
                None,
            )
            off = False
            if (
                role == "A"
                and mode == "elastic"
                and dest is None
                and elastic_start is None
                and owned < n
                and need <= cap[0]
                and not any(
                    j["start"] is not None
                    and j["arrival"] <= now < j["start"] + j["seconds"]
                    for j in leases
                )
            ):
                elastic_start = now
                models.append(models[0])
                active.append([])
                used.append(0.0)
                cap.append(cap[0])
                dest = elastic_gpu
            if pool and role == "A" and len(active[0]) < c["batch"]:
                target = pool.choose(
                    now, need, cap[0] - used[0], cap[0], busy[0], active[0]
                )
                if target is not None:
                    dest, off = 0, target >= 0
                    r["lender"] = target
                    r["kv_device"] = (
                        pool.devices[target] if off else (devices[0] if devices else 0)
                    )
                    r["kv_service"] = f"B{target + 1}" if off else "local"
            if (
                role == "A"
                and mode in ("time", "guard", "space", "memory")
                and need <= cap[0]
                and not queues["B"]
            ):
                fits = remote + need <= limit and (
                    partition or used[b] + remote + need <= cap[b] - c["reserve"]
                )
                safe = mode != "guard" or (
                    not queues["B"]
                    and not active[b]
                    and now - r["t"] + r["inp"] * models[0][4] / c["speed"] < c["ttft"]
                )
                if fits and safe and len(active[0]) < c["batch"] and dest is None:
                    dest, off = 0, True
            if dest is None:
                if need > max(
                    max(cap[i] for i in ids), limit if pool and role == "A" else 0
                ):
                    q.popleft()["status"] = "oversize"
                    continue
                if (
                    role == "B"
                    and remote
                    and not partition
                    and used[b] + need <= cap[b]
                ):
                    for x in active[0]:
                        if x["remote"] and x["recall"] is None:
                            x["recall"] = now
                break
            q.popleft()
            r.update(
                gpu=dest,
                remote=off,
                mem=need,
                admit=now,
                status="running",
                borrowed=off,
            )
            if off:
                remote += need
                if pool:
                    pool.adjust(r["lender"], need, 1)
            else:
                used[dest] += need
            active[dest].append(r)
            wake(dest, now)

    leases = [] if devices is not None else external(c, n - owned, end)
    if pool:
        add(math.nextafter(end, math.inf), "cutoff", None)
    while events:
        if pool:
            yield events[0][0]
        t, _, kind, data = heapq.heappop(events)
        now = min(t, end)
        dt = now - prev
        if remote > 1e-8 and c["cluster"] and c["pricing"] == "fixed" and not partition:
            # Each shared second is billed once and split across simultaneous requests.
            borrowers = [r for r in active[0] if r["remote"]]
            for r in borrowers:
                r["billable_s"] = r.get("billable_s", 0) + dt / len(borrowers)
        kv_area += dt * sum(
            size(i, r["inp"] - r["pre"] + r["done"])
            for i, g in enumerate(active)
            for r in g
        )
        for x in active[0]:
            if x["remote"]:
                x["loan_s"] += dt
                x["gib_s"] += dt * x["mem"]
        prev = now
        if kind == "cutoff" or t > end:
            if pool:
                pool.waiters.pop(engine_id, None)
            break
        if kind == "arrival":
            queues[data["role"]].append(data)
        elif kind == "finish":
            i, group, prefill, count, start = data
            scheduled.remove(i)
            for r in group:
                if prefill:
                    r["pre"] -= count
                    if r["pre"] == 0 and (r["remote"] or pd):
                        r["ready"] = transfer(
                            r,
                            now,
                            size(i, r["inp"]),
                            dest=b if r["remote"] else i,
                            source=na + 1 + int(i == b) if pd else i,
                        )
                else:
                    step = (now - start) / count
                    first = start + step
                    if r["first"] is None:
                        r["first"] = first
                    else:
                        r["gap"] = max(r["gap"], first - r["last"])
                    if count > 1:
                        r["gap"] = max(r["gap"], step)
                    r["last"] = now
                    r["done"] += count
                    if r["done"] >= r["out"]:
                        r.update(finish=now, status="complete")
                        release(r)
                        active[i].remove(r)
                        if r["recall"] is not None and r["recall_s"] is None:
                            r["recall_s"] = now - r["recall"]
            wake(i, now)
        elif kind == "return":
            remote -= data["mem"]
            data.update(
                remote=False, moving=False, recall_s=now - data["recall"], ready=now
            )
            wake(0, now)
        elif kind == "step":
            i = data
            scheduled.remove(i)
            group = []
            for r in active[i][:]:
                if r.get("ready", 0) > now or r.get("moving"):
                    continue
                if r["remote"] and r["recall"] is not None and c["recall"] != "drain":
                    if c["recall"] == "preempt":
                        release(r)
                        active[i].remove(r)
                        r.update(status="preempted", recall_s=now - r["recall"])
                        continue
                    if used[i] + r["mem"] <= cap[i]:
                        used[i] += r["mem"]
                        r["ready"] = transfer(
                            r, now, size(i, r["inp"] - r["pre"] + r["done"])
                        )
                        add(r["ready"], "return", r)
                        r["moving"] = True
                        continue
                if not r["pre"] and not r["bound"]:
                    delta = size(i, r["inp"] + r["done"] + c["quantum"]) - r["mem"]
                    if r["remote"]:
                        outstanding = pool.used[r["lender"]] if pool else remote
                        fits = outstanding + delta <= limit and (
                            partition or used[b] + remote + delta <= cap[b]
                        )
                    else:
                        fits = (
                            used[i]
                            + delta
                            + (remote if i == b and not partition else 0)
                            <= cap[i]
                        )
                    if not fits:
                        release(r)
                        active[i].remove(r)
                        r["status"] = "growth_failed"
                        continue
                    if r["remote"]:
                        remote += delta
                        if pool:
                            pool.adjust(r["lender"], delta)
                    else:
                        used[i] += delta
                    r["mem"] += delta
                group.append(r)
            if group:
                m = models[i]
                pre = next((r for r in group if r["pre"]), None)
                if pre and (
                    not any(not r["pre"] for r in group) or not pre.get("yielded")
                ):
                    group = [pre]
                    pre["yielded"] = True
                    count = min(c["chunk"], pre["pre"])
                    cost = m[4] * count / c["speed"]
                    device = (na + 1 + int(i == b)) if pd else i
                else:
                    if pre:
                        pre["yielded"] = False
                    pre = None
                    group = [r for r in group if not r["pre"]]
                    count = min(c["quantum"], min(r["out"] - r["done"] for r in group))
                    context = sum(r["inp"] + r["done"] for r in group) / len(group)
                    cost = (
                        m[5]
                        * count
                        * (1 + 0.075 * (len(group) - 1) + 0.02 * context / 4096)
                        / c["speed"]
                    )
                    device = owned if i == elastic_gpu else i
                start = max(now, busy[device])
                if partition and device == b:
                    cost /= 1 - c["share"]
                loans = [r for r in group if r["remote"]] if not pre else []
                attn = 0.25 * cost * len(loans) / len(group)
                local = cost - attn if mode != "memory" else cost
                work += min(local, max(0, end - start)) * (
                    1 - c["share"] if partition and device == b else 1
                )
                stop = start + local
                if loans:
                    for r in loans:
                        gb = (
                            size(i, r["inp"] + r["done"])
                            if mode == "memory"
                            else (4 * m[3] * 2 * m[2] / 2**30)
                        ) * count
                        ready = transfer(r, start, gb, 2 * m[2] * count)
                    if pool:
                        # Independent partitions execute concurrently. The batch waits for the last.
                        destinations = {}
                        for r in loans:
                            destinations.setdefault(r["lender"], []).append(r)
                        for j, items in destinations.items():
                            begin = max(ready, pool.free_at[j])
                            finish = begin + attn * len(items) / len(loans) / pool.share
                            pool.free_at[j] = finish
                            actual = max(0, min(end, finish) - begin) * pool.share
                            work += actual
                            for r in items:
                                r["compute_s"] += actual / len(items)
                        ready = max(pool.free_at[j] for j in destinations)
                    elif mode != "memory":
                        begin = max(ready, part_free if partition else busy[b])
                        ready = begin + attn / (c["share"] if partition else 1)
                        actual = max(0, min(end, ready) - begin) * (
                            c["share"] if partition else 1
                        )
                        work += actual
                        for r in loans:
                            r["compute_s"] += actual / len(loans)
                        if partition:
                            part_free = ready
                        else:
                            busy[b] = ready
                    stop = max(stop, ready) + (1 - c["overlap"]) * min(
                        local, ready - start
                    )
                busy[device] = stop
                scheduled.add(i)
                add(stop, "finish", (i, group, bool(pre), count, now))
            elif active[i]:
                wake(i, min(r["ready"] for r in active[i]))
        admit("B")
        admit("A")
        if pool:
            if queues["A"] and len(active[0]) < c["batch"]:
                pool.waiters[engine_id] = add
            else:
                pool.waiters.pop(engine_id, None)
        assert (
            remote >= -1e-7
            and remote <= limit * (len(pool.devices) if pool else 1) + 1e-7
        )
        assert all(-1e-7 <= u <= k + 1e-7 for u, k in zip(used, cap))
        assert partition or used[b] + remote <= cap[b] + 1e-7
        if not history or now - history[-1][0] >= 1 or not events:
            history.append(
                [
                    round(now, 3),
                    round(used[0], 4),
                    round(used[b], 4),
                    round(remote, 4),
                    len(queues["A"]),
                    len(queues["B"]),
                ]
            )
    if not history or history[-1][0] < end:
        history.append(
            [
                end,
                round(used[0], 4),
                round(used[b], 4),
                round(remote, 4),
                len(queues["A"]),
                len(queues["B"]),
            ]
        )
    if devices is not None:
        return log, history, work, kv_area, link_time
    return settle(
        c,
        mode,
        log,
        history,
        leases,
        elastic_start,
        work,
        kv_area,
        link_time,
        na,
        limit,
    )


def settle(
    c,
    mode,
    log,
    history,
    leases,
    elastic_start,
    work,
    kv_area,
    link_time,
    na,
    limit,
    *,
    nb=1,
    pairs=1,
):
    end = c["seconds"] + c["drain"]
    n = c["nodes"] * c["cards"]
    pd = int(c["pd"])
    price = c["price"] / 3600
    extra = 0 if elastic_start is None else end - elastic_start
    if extra and leases:
        # No outstanding external leases at scale-out. Replay subsequent arrivals with one fewer slot.
        slots = n - na - 2 - 2 * pd
        free = [elastic_start] * slots
        rng = random.Random(c["seed"] + 91)
        for job in leases:
            rng.expovariate(c["demand"] / c["duration"])
            duration = rng.expovariate(1 / c["duration"])
            if job["arrival"] > elastic_start:
                start = max(job["arrival"], free[0]) if free else end
                if start < end and start - job["arrival"] <= c["wait"]:
                    stop = min(end, start + duration)
                    heapq.heapreplace(free, stop)
                    job.update(start=start, seconds=stop - start)
                else:
                    job.update(start=None, seconds=0)
    ext = sum(j["seconds"] for j in leases)
    p_a = pd * na if c["cluster"] else pd
    p_b = pd * nb if c["cluster"] else pd
    rent_a = price * ((na + p_a) * end + extra)
    rent_b = price * (nb + p_b) * end
    ext_income = ext * price
    rate = c["fixed"]
    factor = 1
    if c["pricing"] in ("dynamic", "risk"):
        factor = 1 + 0.25 / (1 + c["demand"])
        if c["pricing"] == "risk":
            factor += 0.1 if c["recall"] == "drain" else 0
    partition = mode in ("space", "static") and limit > 0
    reservation = 0
    if partition:
        reservation = (
            (
                rate
                if c["pricing"] == "fixed"
                else limit * c["memory_rate"] + c["share"] * c["compute_rate"]
            )
            * end
            / 3600
            * factor
        )
    reservation *= pairs
    for r in log:
        r["ttft"] = None if r["first"] is None else r["first"] - r["t"]
        r["tpot"] = (
            (r["last"] - r["first"]) / (r["done"] - 1) if r["done"] > 1 else None
        )
        r["e2e"] = None if r["finish"] is None else r["finish"] - r["t"]
        r["good"] = bool(
            r["finish"]
            and r["ttft"] <= c["ttft"]
            and (r["tpot"] or 0) <= c["tpot"]
            and r["gap"] <= c["gap"]
            and r["e2e"] <= c["e2e"]
        )
        usage = r["gib_s"] * c["memory_rate"] + r["compute_s"] * c["compute_rate"]
        if c["pricing"] == "fixed":
            usage = rate * (r.get("billable_s", 0) if c["cluster"] else r["loan_s"])
        r["fee"] = factor * (
            (0 if partition else usage / 3600) + r["gb"] * c["traffic_rate"]
        )
    fee = reservation + sum(r["fee"] for r in log)
    credit = (1 - c["commission"]) * fee
    stats = {}
    for role, rent in [("A", rent_a + fee), ("B", rent_b - credit)]:
        group = [r for r in log if r["role"] == role]
        good = sum(r["good"] for r in group)
        tokens = sum(r["done"] for r in group if r["good"])
        refund = min(max(0, rent), c["penalty"] * (len(group) - good))
        net = rent - refund
        stats[role] = dict(
            arrivals=len(group),
            completed=sum(r["finish"] is not None for r in group),
            good=good,
            slo=good / len(group) if group else None,
            cost=net,
            refund=refund,
            per_good=net / good if good else None,
            per_million=net * 1e6 / tokens if tokens else None,
            good_tokens=tokens,
            loans=sum(bool(r.get("borrowed")) for r in group),
            **{
                key + str(p): percentile(
                    [r[key] for r in group if r["finish"]], p / 100
                )
                for key in ["ttft", "tpot", "gap", "e2e", "recall_s"]
                for p in (50, 95, 99)
            },
        )
    refunds = sum(s["refund"] for s in stats.values())
    # Use GPU-seconds so elastic deployments pay for only their actual duration.
    main_seconds = (na + nb + p_a + p_b) * end + extra
    capacity = n * end
    main_income = rent_a + rent_b + fee - credit - refunds
    main_util = work / main_seconds
    saturated = c["demand_mode"] == "saturated"
    if saturated:
        ext = capacity - main_seconds
        ext_income = main_income * (ext / main_seconds)
    revenue = main_income + ext_income
    assert abs(revenue - stats["A"]["cost"] - stats["B"]["cost"] - ext_income) < 1e-7
    busy = work + ext * (main_util if saturated else c["external_busy"])
    assert busy <= n * end + 1e-6
    energy = (n * end * c["idle"] + busy * (c["power"] - c["idle"])) / 3600
    profit = revenue - energy * c["electricity"] - n * end * c["depreciation"] / 3600
    return dict(
        mode=mode,
        **({"scheduler": "partition_headroom_v1"} if mode == "static" else {}),
        **stats,
        revenue=revenue,
        profit=profit,
        rent_a=rent_a,
        rent_b=rent_b,
        fee=fee,
        reservation=reservation,
        credit=credit,
        demand_mode=c["demand_mode"],
        main_revenue=main_income,
        main_gpus=main_seconds / end,
        other_gpus=ext / end,
        main_util=main_util,
        main_good_tokens_per_gpu_s=sum(s["good_tokens"] for s in stats.values())
        / main_seconds,
        revenue_per_gpu=revenue / n,
        profit_per_gpu=profit / n,
        external=ext_income,
        accepted=sum(j["seconds"] > 0 for j in leases),
        offered=len(leases),
        util=busy / (n * end),
        rented=(main_seconds + ext) / capacity,
        kv=kv_area / (n * end * c["memory"]),
        goodput=sum(s["good"] for s in stats.values()) / end,
        link_s=link_time,
        recalls=sum(r["recall"] is not None for r in log),
        pending=sum(r["recall"] is not None and r["recall_s"] is None for r in log),
        history=history,
        requests=log,
        leases=leases,
    )


def validate_plan(c, modes):
    total = c["nodes"] * c["cards"]
    supported = [
        m for m in MODES if not c["cluster"] or m not in ("exclusive", "elastic")
    ]
    modes = supported if modes is None else list(modes)
    if not modes or len(set(modes)) != len(modes):
        raise ValueError("请选择至少一个方案，且方案不能重复")
    for mode in modes:
        if mode not in supported:
            raise ValueError(f"当前模式不支持方案 {mode}")
        if c["cluster"]:
            required = (c["hot"] + c["cold"]) * (1 + c["pd"])
            label = f"{c['hot']} 热 + {c['cold']} 冷"
        else:
            required = 2 + 2 * c["pd"]
            if mode == "exclusive":
                required += c["replicas"] - 1
            if mode == "elastic":
                required += 1
            label = {"exclusive": "多副本独占", "elastic": "按需加卡"}.get(mode, mode)
        if total < required:
            layout = "PD 分离" if c["pd"] else "PD 混部"
            raise ValueError(
                f"{layout}（{label}）需要 {required} 张 GPU，当前 {total} 张，缺 {required - total} 张。"
            )
    for role in ("a", "b"):
        pool = c["pool_" + role]
        available = c["memory"] - MODELS[c["model_" + role]][0] - 1
        if pool <= 0 or pool > available + 1e-9:
            raise ValueError(
                f"{role.upper()} 的 KV 池需大于 0 且不能超过扣除权重和工作区后的 {available:.3f} GiB"
            )
    if any(m in ("static", "space", "time", "memory", "guard") for m in modes):
        if c["reserve"] + c["loan"] > c["pool_b"] + 1e-9:
            raise ValueError(
                f"借用上限 {c['loan']} GiB 与冷卡预留 {c['reserve']} GiB 之和超过 B 的 KV 池 {c['pool_b']} GiB，请降低上限或预留。"
            )
        if (
            c["loan"]
            and c["loan"] >= c["pool_b"]
            and any(m in ("static", "space") for m in modes)
        ):
            raise ValueError("空间分区后冷服务必须保留可用 KV 容量")
    return modes


def simulate(options, modes=None):
    unknown = options.keys() - DEFAULT.keys() - {"cpu_a", "cpu_b"}
    if unknown:
        raise ValueError("未知配置项：" + ", ".join(sorted(unknown)))
    c = {**DEFAULT, **{k: v for k, v in options.items() if k not in ("cpu_a", "cpu_b")}}
    for k, v in DEFAULT.items():
        x = c[k]
        if type(v) in (int, float):
            if type(x) not in (int, float) or not math.isfinite(x) or x < 0:
                raise ValueError(k)
            if (
                k
                in (
                    "nodes",
                    "cards",
                    "cores",
                    "replicas",
                    "batch",
                    "chunk",
                    "quantum",
                    "seed",
                )
                and type(x) != int
            ):
                raise ValueError(k)
        elif not isinstance(x, type(v)):
            raise ValueError(k)
    for k in (
        "seconds",
        "nodes",
        "cards",
        "cores",
        "speed",
        "batch",
        "chunk",
        "quantum",
        "link",
        "network",
        "duration",
    ):
        if not c[k]:
            raise ValueError(k)
    for k in ("sample", "commission", "external_busy", "overlap", "target"):
        if c[k] > 1:
            raise ValueError(k)
    if c["demand_mode"] not in ("saturated", "limited", "none"):
        raise ValueError("未知集群需求模式")
    if c["pricing"] not in ("usage", "fixed", "dynamic", "risk") or c["recall"] not in (
        "drain",
        "migrate",
        "preempt",
    ):
        raise ValueError("未知计费或回收策略")
    if c["model_a"] not in MODELS or c["model_b"] not in MODELS:
        raise ValueError("未知模型")
    if c["cluster"]:
        if any(type(c[k]) is not int or c[k] < 1 for k in ("hot", "cold")):
            raise ValueError("冷热服务数量必须是正整数")
        configure(c)
        for key in (
            "memory",
            "speed",
            "link",
            "network",
            "pool_a",
            "pool_b",
            "cpu_a",
            "cpu_b",
            "traffic_rate",
        ):
            if key in options and options[key] != c[key]:
                raise ValueError(
                    f"{key} 与当前模板或计价方式冲突，自动值为 {c[key]}，请移除此覆盖项或修改模板"
                )
    modes = validate_plan(c, modes)
    if c["power"] < c["idle"]:
        raise ValueError("满载功率应大于等于空闲功率")
    if (
        not 0 < c["share"] < 1
        or not 1 <= c["replicas"] <= 256
        or c["nodes"] * c["cards"] > 512
        or c["cores"] > 4096
    ):
        raise ValueError("检查分区比例、卡数、副本数和 CPU 数")
    if c["seconds"] + c["drain"] > 86400 or (
        c["demand_mode"] == "limited"
        and c["demand"] * c["seconds"] / c["duration"] > 100000
    ):
        raise ValueError("模拟规模过大")
    maximum = (
        300
        if c["trace"] in WINDOWS
        else {"azure": 1800, "thinking": 3900}.get(c["trace"], 86400)
    )
    if c["seconds"] > maximum:
        raise ValueError(f"该数据窗口最长 {maximum} 秒")
    stream = sorted(requests(c))
    if len(stream) > 100000:
        raise ValueError("单次回放上限为 10 万条，请缩短窗口或降低采样率")
    if not stream:
        raise ValueError("没有请求，请扩大窗口或提高采样率")
    if any(r[4] < 1 or r[3] < 0 or (r[5] and r[4] > r[5]) for r in stream):
        raise ValueError("请求长度或公开上限错误")
    results = []
    if c["cluster"]:
        groups, ready = distribute(c, stream)
    for mode in modes:
        results.append(
            cluster_run(c, mode, groups, ready)
            if c["cluster"]
            else run(c, mode, stream)
        )
    eligible = [
        r
        for r in results
        if r["mode"] in ("single", "exclusive", "elastic")
        and all((r[k]["slo"] or 0) >= c["target"] for k in "AB")
    ]
    base = min(eligible, key=lambda r: r["rent_a"]) if eligible else None
    for r in results:
        r["passes"] = None
        if base and base["A"]["cost"] > 0 and base["B"]["cost"] > 0:
            r["passes"] = bool(
                r["A"]["cost"] <= 0.85 * base["A"]["cost"]
                and r["B"]["cost"] <= 0.95 * base["B"]["cost"]
                and r["revenue"] >= 0.95 * base["revenue"]
                and r["util"] >= base["util"] + 0.1
                and r["B"]["slo"] >= base["B"]["slo"] - 0.01
                and all(
                    r[k]["slo"] >= c["target"]
                    and all(
                        (r[k][m] or 0) <= 1.1 * (base[k][m] or 0)
                        for m in ("ttft99", "tpot99")
                    )
                    for k in "AB"
                )
            )
    return {"config": c, "baseline": base["mode"] if base else None, "results": results}


def distribute(c, stream):
    counts = {"A": c["hot"], "B": c["cold"]}
    groups = [[] for _ in range(max(counts.values()))]
    positions = {"A": 0, "B": 0}
    if c["trace"] == "synthetic":
        for i, group in enumerate(groups):
            sample = stream if not i else requests(dict(c, seed=c["seed"] + i * 1009))
            for t, role, idx, *rest in sample:
                if i < counts[role]:
                    group.append((t, role, i * 100001 + idx, *rest))
            group.sort()
    else:
        for row in stream:
            role = row[1]
            groups[positions[role] % counts[role]].append(row)
            positions[role] += 1
    if sum(map(len, groups)) > 100000:
        raise ValueError("总请求超过 10 万条，请缩短窗口")
    cpu = [0.0] * (c["cores"] * c["nodes"])
    ready = {}
    for t, role, idx, inp, *_ in heapq.merge(*groups):
        finish = max(cpu[0], t) + inp * c["cpu_" + role.lower()] / 1e6
        heapq.heapreplace(cpu, finish)
        ready[role, idx] = finish
    return groups, ready


def cluster_run(c, mode, groups, ready):
    hot, cold = c["hot"], c["cold"]
    pairs = min(hot, cold)
    end = c["seconds"] + c["drain"]
    owned = (hot + cold) * (1 + c["pd"])
    leases = external(c, c["nodes"] * c["cards"] - owned, end)
    log, services, changes = [], [], []
    work = area = communication = 0.0
    layouts = []
    for i in range(len(groups)):
        paired = i < pairs
        first = i * 2 if paired else pairs + i
        devices = [first, first + 1] if paired else [first, first]
        if c["pd"]:
            # Index D cards first, then the corresponding dedicated P cards.
            devices += [gpu + hot + cold for gpu in devices]
        layouts.append(devices)
    pool = (
        LendingPool(c, [layout[1] for layout in layouts[:cold]])
        if mode == "static" and c["loan"]
        else None
    )
    engines = [
        events_for(
            c,
            mode if i < pairs or pool else "single",
            stream,
            devices=layouts[i],
            arrival_times=ready,
            pool=pool,
            engine_id=i,
        )
        for i, stream in enumerate(groups)
    ]
    for i, (part, h, w, a, l) in enumerate(drive(engines, pool)):
        devices = layouts[i]
        paired = i < pairs
        work += w
        area += a
        communication += l
        for role, count in (("A", hot), ("B", cold)):
            if i >= count:
                continue
            name = f"{role}{i + 1}"
            gpu = devices[int(role == "B")]
            services.append(
                {
                    "name": name,
                    "gpu": gpu,
                    "prefill_gpu": devices[2 + int(role == "B")] if c["pd"] else gpu,
                    "peer": ("B" if role == "A" else "A") + str(i + 1)
                    if paired
                    else None,
                }
            )
            for r in part:
                if r["role"] == role:
                    r["service"] = name
                    r["device"] = gpu
                    r["prefill_device"] = services[-1]["prefill_gpu"]
        log.extend(part)
        previous = [0] * 5
        for t, *values in h:
            changes.append((t, [x - y for x, y in zip(values, previous)]))
            previous = values
    history = []
    totals = [0] * 5
    for t, delta in sorted(changes, key=lambda x: x[0]):
        totals = [round(x + y, 5) for x, y in zip(totals, delta)]
        if history and history[-1][0] == t:
            history.pop()
        history.append([t, *totals])
    log.sort(key=lambda r: r["t"])
    result = settle(
        c,
        mode,
        log,
        history,
        leases,
        None,
        work,
        area,
        communication,
        hot,
        min(c["loan"], max(0, c["pool_b"] - c["reserve"])),
        nb=cold,
        pairs=cold if pool else pairs,
    )
    by_name = {service["name"]: [] for service in services}
    for r in log:
        by_name[r["service"]].append(r)
    if pool:
        received = Counter(r["kv_service"] for r in log if r.get("borrowed"))
        result["partition_peak_gib"] = dict(zip(pool.devices, pool.peak))
        # Fixed reservations cover each partition once. Share their cost between
        # hot tenants by KV-seconds, or equally for an entirely idle partition.
        fees = {name: 0.0 for name in by_name}
        peers = {name: set() for name in by_name}
        weights = {}
        for r in log:
            if r.get("borrowed"):
                src, dst = r["service"], r["kv_service"]
                peers[src].add(dst)
                peers[dst].add(src)
                fees[src] += r["fee"]
                fees[dst] += r["fee"]
                amounts = weights.setdefault(dst, {})
                amounts[src] = amounts.get(src, 0) + r["gib_s"]
        for j in range(cold):
            dst = f"B{j + 1}"
            amounts = weights.get(dst, {})
            if not sum(amounts.values()):
                amounts = {f"A{k + 1}": 1 for k in range(hot)}
            total = sum(amounts.values())
            charge = result["reservation"] / cold
            fees[dst] += charge
            for src, amount in amounts.items():
                fees[src] += charge * amount / total
    for service in services:
        items = by_name[service["name"]]
        borrower = service["name"].startswith("A")
        pair_fee = 0
        if pool:
            service["received"] = received[service["name"]]
            service["peer"] = ", ".join(sorted(peers[service["name"]])) or None
            pair_fee = fees[service["name"]]
        elif service["peer"]:
            source = items if borrower else by_name[service["peer"]]
            pair_fee = result["reservation"] / pairs + sum(r["fee"] for r in source)
        service["transfer"] = (
            pair_fee if borrower else -(1 - c["commission"]) * pair_fee
        )
        service["cost"] = (1 + c["pd"]) * end * c["price"] / 3600 + service["transfer"]
        service.update(
            arrivals=len(items),
            good=sum(r["good"] for r in items),
            completed=sum(r["finish"] is not None for r in items),
            loans=sum(bool(r.get("borrowed")) for r in items),
        )
    result["services"] = services
    return result
