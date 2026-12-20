"""Put a person between the agent and the order.

The agent sometimes slips: with probability `slip` an order comes out `size` times too large. Ten is the classic
extra zero. Smaller sizes are the hard case, because a double order does not look strange.
A reviewer catches a bad order with probability `catch` and replaces it with the usual amount. The question is not
whether review helps. It is how much review buys how much safety.
"""
import random

USUAL = 24          # what the reviewer orders instead


def gated(policy, mode, seed, slip=0.02, catch=0.95, factor=2.0, size=10):
    """mode: 'none' (agent orders alone), 'all' (a person reads every order), 'flagged' (only unusual ones)."""
    if mode not in ("none", "all", "flagged"):
        raise ValueError(mode)
    rng, recent = random.Random(f"g{seed}"), []
    stats = {"orders": 0, "reviews": 0, "slips": 0, "caught": 0}

    def decide(seen):
        want = policy(seen)
        # Draw every day, so all three modes meet the same slips on the same days.
        slipped, caught = rng.random() < slip, rng.random() < catch
        if want == 0:
            return 0
        stats["orders"] += 1
        order = round(want * size) if slipped else want
        stats["slips"] += slipped
        typical = sum(recent) / len(recent) if recent else USUAL
        unusual = order > factor * typical
        if mode == "all" or (mode == "flagged" and unusual):
            stats["reviews"] += 1
            if slipped and caught:
                stats["caught"] += 1
                order = USUAL
        if not unusual:
            recent.append(order)
            del recent[:-10]
        return order
    decide.stats = stats
    return decide
