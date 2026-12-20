"""One product, one branch, one decision a day: how many cases to order.

Order of events each day: deliveries arrive, the buyer sees the recorded stock, orders, then customers buy.
Unmet demand is lost. Everything random comes from a seeded generator, so a run can be replayed exactly.
"""
import math
import random
from dataclasses import dataclass

HOLD, SHORT, TRIP = 1.0, 9.0, 12.0   # per case per day held, per case short, per order placed
MAX_STOCK = 400


@dataclass(frozen=True)
class Branch:
    name: str
    demand: float = 12.0          # average cases a day
    lead: tuple = (2, 2)          # days, uniform between the two, inclusive
    fill: tuple = (1.0, 1.0)      # share of each order the supplier really ships
    miscount: float = 0.0         # chance a day's sales or receipts are recorded wrong
    recount_every: int = 14       # days between full stock counts, which fix the record


BRANCHES = {
    "stable": Branch("stable"),
    "high-turnover": Branch("high-turnover", miscount=0.35),
    "flaky-supplier": Branch("flaky-supplier", lead=(1, 5), fill=(0.6, 1.0)),
}
WEEK = (0.8, 0.8, 0.9, 1.0, 1.3, 1.4, 0.8)   # Friday and Saturday are busy


def poisson(rng, mean):
    limit, k, p = math.exp(-mean), 0, 1.0
    while True:
        p *= rng.random()
        if p <= limit:
            return k
        k += 1


class World:
    def __init__(self, branch, seed):
        # Separate streams: demand is identical for every policy on the same seed, so comparisons are paired.
        self.b = branch
        self.rng_demand = random.Random(f"d{seed}")
        self.rng_supply = random.Random(f"s{seed}")
        self.rng_count = random.Random(f"c{seed}")
        self.day, self.stock, self.record = 0, 30, 30
        self.pipeline = []        # (arrival day, cases really coming, cases ordered)

    def morning(self):
        """Receive deliveries; return what the buyer can see: (recorded stock, cases on order, weekday)."""
        for item in [p for p in self.pipeline if p[0] <= self.day]:
            self.pipeline.remove(item)
            self.stock = min(MAX_STOCK, self.stock + item[1])
            self.record += item[1]
        if self.day % self.b.recount_every == 0:
            self.record = self.stock
        return max(0, self.record), sum(p[2] for p in self.pipeline), self.day % 7

    def step(self, order):
        """Place an order, then serve the day. Returns a dict of what happened."""
        if order > 0:
            share = self.rng_supply.uniform(*self.b.fill)
            self.pipeline.append((self.day + self.rng_supply.randint(*self.b.lead), round(order * share), order))
        want = poisson(self.rng_demand, self.b.demand * WEEK[self.day % 7])
        sold = min(want, self.stock)
        self.stock -= sold
        slip, size = self.rng_count.random(), self.rng_count.randint(1, 8)
        self.record -= sold
        if slip < self.b.miscount:            # shrink, a missed scan, a case put in the wrong slot
            self.record += size
        short = want - sold
        self.day += 1
        return {"want": want, "sold": sold, "short": short, "stock": self.stock, "order": order,
                "cost": HOLD * self.stock + SHORT * short + (TRIP if order > 0 else 0)}
