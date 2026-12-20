"""Three ways to decide an order. Each is a function of what the buyer can see, never of the true stock."""
import math
import random

from .world import WEEK, World

LOT = 6                       # orders come in half-layers of 6 cases
ACTIONS = tuple(range(0, 61, LOT))


def order_up_to(level):
    """Order enough to bring stock plus on-order back up to a fixed level."""
    def policy(seen):
        record, coming, _ = seen
        gap = level - record - coming
        return math.ceil(gap / LOT) * LOT if gap > 0 else 0
    return policy


def textbook_level(demand=12.0, lead=2, z=1.64):
    """Mean demand over lead time plus a day, plus safety stock. Uses the lead time the supplier promises."""
    cover = demand * (lead + 1)
    return math.ceil(cover + z * math.sqrt(cover))


def run(branch, policy, seed, days=180, warmup=14):
    w, log = World(branch, seed), []
    for _ in range(days):
        log.append(w.step(policy(w.morning())))
    return log[warmup:]


def mean_cost(log):
    return sum(d["cost"] for d in log) / len(log)


def tuned_level(branch, seeds, levels=range(24, 121, 4)):
    """The best fixed level on the training seeds. Same information the learner gets."""
    return min(levels, key=lambda s: sum(mean_cost(run(branch, order_up_to(s), x)) for x in seeds))


def _state(seen):
    record, coming, weekday = seen
    position = min(24, (record + coming) // 5)
    ahead = sum(WEEK[(weekday + k) % 7] for k in range(3))
    return position, 0 if ahead < 2.6 else 1 if ahead < 3.2 else 2


def q_learning(branch, seeds, days=180, seed=0, gamma=0.97):
    """Tabular Q-learning on recorded stock position and how busy the next three days are."""
    rng, q, visits = random.Random(seed), {}, {}
    n = len(seeds)
    for i, world_seed in enumerate(seeds):
        w = World(branch, world_seed)
        eps = max(0.02, 1 - i / (0.7 * n))
        s = _state(w.morning())
        for _ in range(days):
            row = q.setdefault(s, [0.0] * len(ACTIONS))
            a = rng.randrange(len(ACTIONS)) if rng.random() < eps else max(range(len(ACTIONS)), key=row.__getitem__)
            reward = -w.step(ACTIONS[a])["cost"]
            s2 = _state(w.morning())
            visits[s, a] = visits.get((s, a), 0) + 1
            rate = 1 / visits[s, a] ** 0.6
            row[a] += rate * (reward + gamma * max(q.get(s2, [0.0])) - row[a])
            s = s2
    return from_table({s: ACTIONS[max(range(len(ACTIONS)), key=row.__getitem__)] for s, row in q.items()}, branch.demand)


def from_table(table, demand):
    """A learned table, falling back to the textbook rule in states it never met."""
    fallback = order_up_to(textbook_level(demand))

    def policy(seen):
        return table[_state(seen)] if _state(seen) in table else fallback(seen)
    policy.table = table
    return policy
