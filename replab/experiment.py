"""Train on one set of seeds, report on another, with paired bootstrap intervals."""
import json
import random
import sys
from multiprocessing import Pool

from .gate import gated
from .policies import from_table, mean_cost, order_up_to, q_learning, run, textbook_level, tuned_level
from .world import BRANCHES

TRAIN, TUNE, TEST = range(40_000), range(1_000, 1_060), range(900_000, 900_200)


def interval(values, seed=0, n=2000):
    rng, k = random.Random(seed), len(values)
    means = sorted(sum(rng.choices(values, k=k)) / k for _ in range(n))
    return sum(values) / k, means[int(0.025 * n)], means[int(0.975 * n)]


def summary(logs):
    costs = [mean_cost(log) for log in logs]
    want, sold = (sum(d[k] for log in logs for d in log) for k in ("want", "sold"))
    return {"cost": interval(costs), "fill": sold / want, "short_days": sum(d["short"] > 0 for log in logs for d in log) / sum(map(len, logs)),
            "stock": sum(d["stock"] for log in logs for d in log) / sum(map(len, logs)), "_costs": costs}


def candidate(job):
    name, n, gamma, seed = job
    policy = q_learning(BRANCHES[name], range(10_000 + 100_000 * seed, 10_000 + 100_000 * seed + n), gamma=gamma, seed=seed)
    return name, gamma, seed, policy.table


def best_learner(name, found, tune):
    """Pick the learner's best run on tuning seeds, so it competes with its own best foot forward."""
    b, scored = BRANCHES[name], []
    for who, gamma, seed, table in found:
        if who == name:
            p = from_table(table, b.demand)
            scored.append((sum(mean_cost(run(b, p, s)) for s in tune) / len(tune), gamma, seed, p))
    scored.sort(key=lambda x: x[0])
    return scored[0][3], {"runs": len(scored), "best_gamma": scored[0][1], "tuning_costs": [round(x[0], 1) for x in scored]}


def main(train=TRAIN, tune=TUNE, test=TEST, repeats=4, out="results/results.json"):
    result = {"branches": {}, "gate": {}, "replay": {}, "slip_size": {}, "seeds": {"train": len(train), "test": len(test)}}
    jobs = [(b, len(train), g, s) for b in BRANCHES for g in (0.9, 0.97, 0.99) for s in range(repeats)]
    with Pool() as pool:
        found = pool.map(candidate, jobs, chunksize=1)
    for name, b in BRANCHES.items():
        level = tuned_level(b, tune)
        learned, how = best_learner(name, found, tune)
        policies = {"textbook": order_up_to(textbook_level()), "tuned": order_up_to(level), "q-learning": learned}
        rows = {k: summary([run(b, p, s) for s in test]) for k, p in policies.items()}
        for r in rows.values():
            r["vs_tuned"] = interval([a - c for a, c in zip(r["_costs"], rows["tuned"]["_costs"], strict=True)])
        result["branches"][name] = {"levels": {"textbook": textbook_level(), "tuned": level}, "learner": how,
                                    "policies": {k: {a: v for a, v in r.items() if a[0] != "_"} for k, r in rows.items()}}
        result["replay"][name] = {k: [[d["stock"], d["short"], d["order"]] for d in run(b, p, test[0], days=74)] for k, p in policies.items()}
        modes = {}
        for mode in ("none", "all", "flagged"):
            logs, tot = [], {"orders": 0, "reviews": 0, "slips": 0, "caught": 0}
            for s in test:
                g = gated(order_up_to(level), mode, s)
                logs.append(run(b, g, s))
                for key in tot:
                    tot[key] += g.stats[key]
            r = summary(logs)
            modes[mode] = {"cost": r["cost"], "fill": r["fill"], **tot}
        result["gate"][name] = modes
    b, level = BRANCHES["stable"], result["branches"]["stable"]["levels"]["tuned"]
    for size in (1.5, 2, 3, 5, 10):
        row = {}
        for mode in ("none", "flagged", "all"):
            costs, caught, slips = [], 0, 0
            for s in test:
                g = gated(order_up_to(level), mode, s, size=size)
                costs.append(mean_cost(run(b, g, s)))
                caught, slips = caught + g.stats["caught"], slips + g.stats["slips"]
            row[mode] = {"cost": sum(costs) / len(costs), "caught": caught, "slips": slips}
        result["slip_size"][str(size)] = row
    with open(out, "w") as f:
        json.dump(result, f, indent=1)
    return result


def report(r):
    for name, b in r["branches"].items():
        print(f"\n{name}  (textbook level {b['levels']['textbook']}, tuned {b['levels']['tuned']})")
        for k, p in b["policies"].items():
            (c, lo, hi), (d, dl, dh) = p["cost"], p["vs_tuned"]
            print(f"  {k:<11} cost/day {c:6.1f} [{lo:.1f}, {hi:.1f}]  fill {p['fill']:.1%}  short days {p['short_days']:.1%}  vs tuned {d:+.1f} [{dl:+.1f}, {dh:+.1f}]")
        for k, g in r["gate"][name].items():
            print(f"  gate {k:<8} cost/day {g['cost'][0]:6.1f}  reviews {g['reviews']}/{g['orders']} ({g['reviews'] / g['orders']:.0%})  slips caught {g['caught']}/{g['slips']}")
    print("\nHow big is the slip? Stable branch, share caught and cost a day")
    for size, row in r["slip_size"].items():
        print(f"  x{size:<4}" + "".join(f"  {m}: {g['caught'] / max(1, g['slips']):4.0%} {g['cost']:5.1f}" for m, g in row.items()))


if __name__ == "__main__":
    report(main(out=sys.argv[1] if len(sys.argv) > 1 else "results/results.json"))
