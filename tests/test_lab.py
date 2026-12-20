import json
import math
import random
import unittest

from replab.experiment import interval
from replab.gate import USUAL, gated
from replab.policies import ACTIONS, from_table, mean_cost, order_up_to, q_learning, run, textbook_level, tuned_level
from replab.world import BRANCHES, HOLD, SHORT, TRIP, Branch, World, poisson


class TestWorld(unittest.TestCase):
    def test_same_seed_same_story(self):
        p = order_up_to(50)
        self.assertEqual(run(BRANCHES["flaky-supplier"], p, 7), run(BRANCHES["flaky-supplier"], p, 7))
        self.assertNotEqual(run(BRANCHES["stable"], p, 7), run(BRANCHES["stable"], p, 8))

    def test_demand_does_not_depend_on_the_policy(self):
        for b in BRANCHES.values():
            a, c = run(b, order_up_to(30), 3), run(b, order_up_to(90), 3)
            self.assertEqual([d["want"] for d in a], [d["want"] for d in c])

    def test_stock_balances_when_nothing_is_lost(self):
        w, ordered, sold = World(BRANCHES["stable"], 1), 0, 0
        for _ in range(60):
            record, coming, _ = w.morning()
            self.assertEqual(record, w.stock)          # no miscounts on the stable branch
            self.assertGreaterEqual(w.stock, 0)
            r = w.step(12)
            ordered, sold = ordered + 12, sold + r["sold"]
        self.assertEqual(30 + ordered, sold + w.stock + sum(p[1] for p in w.pipeline))

    def test_an_empty_shelf_sells_nothing(self):
        w = World(BRANCHES["stable"], 1)
        for _ in range(30):
            w.morning()
            r = w.step(0)
            self.assertGreaterEqual(w.stock, 0)
        self.assertEqual((r["sold"], r["short"]), (0, r["want"]))

    def test_lead_time_is_respected(self):
        w = World(Branch("x", demand=0.0001, lead=(3, 3)), 1)
        w.morning()
        w.step(10)
        seen = []
        for _ in range(4):
            seen.append(w.morning()[0])
            w.step(0)
        self.assertEqual(seen, [30, 30, 40, 40])

    def test_cost_adds_up(self):
        for d in run(BRANCHES["stable"], order_up_to(40), 2):
            self.assertAlmostEqual(d["cost"], HOLD * d["stock"] + SHORT * d["short"] + (TRIP if d["order"] else 0))
            self.assertEqual(d["want"], d["sold"] + d["short"])

    def test_flaky_supplier_ships_short(self):
        w, real, asked = World(BRANCHES["flaky-supplier"], 5), 0, 0
        for _ in range(200):
            w.morning()
            w.step(20)
            real, asked = real + w.pipeline[-1][1], asked + 20
        self.assertTrue(0.75 < real / asked < 0.85)

    def test_miscounts_inflate_the_record_until_a_recount(self):
        w, gaps = World(BRANCHES["high-turnover"], 4), []
        for _ in range(140):
            record, _, _ = w.morning()
            gaps.append((w.day % 14, record - w.stock))
            w.step(12)
        self.assertTrue(all(g == 0 for day, g in gaps if day == 0))
        self.assertGreater(max(g for _, g in gaps), 5)

    def test_poisson_mean(self):
        rng = random.Random(0)
        self.assertAlmostEqual(sum(poisson(rng, 12) for _ in range(20_000)) / 20_000, 12, delta=0.15)


class TestPolicies(unittest.TestCase):
    def test_order_up_to_rounds_up_and_never_goes_negative(self):
        p = order_up_to(46)
        self.assertEqual(p((40, 0, 0)), 6)
        self.assertEqual(p((20, 20, 0)), 6)
        self.assertEqual(p((20, 0, 0)), 30)
        self.assertEqual(p((46, 0, 0)), 0)
        self.assertEqual(p((90, 0, 0)), 0)

    def test_textbook_level(self):
        self.assertEqual(textbook_level(12, 2, 1.64), math.ceil(36 + 1.64 * 6))

    def test_tuning_never_loses_to_the_levels_it_tried(self):
        b, seeds = BRANCHES["flaky-supplier"], range(5)
        best = tuned_level(b, seeds, levels=(30, 50, 70, 90))
        cost = {s: sum(mean_cost(run(b, order_up_to(s), x)) for x in seeds) for s in (30, 50, 70, 90)}
        self.assertEqual(best, min(cost, key=cost.get))

    def test_learning_beats_ordering_at_random(self):
        b, rng = BRANCHES["stable"], random.Random(1)
        learned = q_learning(b, range(800))
        score = lambda p: sum(mean_cost(run(b, p, s)) for s in range(9_000, 9_020))  # noqa: E731
        self.assertLess(score(learned), 0.6 * score(lambda seen: rng.choice(ACTIONS)))

    def test_unknown_states_fall_back_to_the_textbook_rule(self):
        self.assertEqual(from_table({}, 12.0)((10, 0, 2)), order_up_to(46)((10, 0, 2)))


class TestGate(unittest.TestCase):
    def play(self, mode, **kw):
        g = gated(order_up_to(46), mode, 11, **kw)
        return run(BRANCHES["stable"], g, 11, days=400), g.stats

    def test_modes_review_what_they_say(self):
        self.assertEqual(self.play("none")[1]["reviews"], 0)
        s = self.play("all")[1]
        self.assertEqual(s["reviews"], s["orders"])
        s = self.play("flagged")[1]
        self.assertTrue(0 < s["reviews"] < 0.2 * s["orders"])

    def test_a_perfect_reviewer_stops_every_extra_zero(self):
        for mode in ("all", "flagged"):
            log, s = self.play(mode, catch=1.0)
            self.assertGreater(s["slips"], 0)
            self.assertEqual(s["caught"], s["slips"])
            self.assertLessEqual(max(d["order"] for d in log), 60)

    def test_a_reviewer_who_misses_changes_nothing(self):
        self.assertEqual(self.play("all", catch=0.0)[0], self.play("none")[0])

    def test_no_slips_no_difference(self):
        self.assertEqual(self.play("all", slip=0)[0], self.play("none", slip=0)[0])

    def test_small_slips_get_past_the_flag(self):
        big, small = self.play("flagged", size=10)[1], self.play("flagged", size=1.5)[1]
        self.assertGreater(big["caught"] / big["slips"], small["caught"] / small["slips"])

    def test_bad_mode_is_refused(self):
        with self.assertRaises(ValueError):
            gated(order_up_to(46), "sometimes", 1)

    def test_replacement_is_a_normal_order(self):
        self.assertIn(USUAL, ACTIONS)


class TestReport(unittest.TestCase):
    def test_interval_brackets_the_mean(self):
        mean, lo, hi = interval([1.0, 2.0, 3.0, 4.0] * 25)
        self.assertEqual(mean, 2.5)
        self.assertTrue(lo < mean < hi and hi - lo < 0.6)

    def test_published_numbers_match_the_readme(self):
        with open("results/results.json") as f, open("README.md") as g:
            r, text = json.load(f), g.read()
        for name, b in r["branches"].items():
            row = next(line for line in text.splitlines() if line.startswith(f"| {name} |"))
            for k in ("textbook", "tuned", "q-learning"):
                self.assertIn(f"{b['policies'][k]['cost'][0]:.1f}", row)
        g = r["gate"]["stable"]
        self.assertIn(f"{g['flagged']['reviews'] / g['flagged']['orders']:.0%} of orders", text)


if __name__ == "__main__":
    unittest.main()
