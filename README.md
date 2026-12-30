# replenishment-lab

[![ci](https://github.com/aarongeorge97/replenishment-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/aarongeorge97/replenishment-lab/actions/workflows/ci.yml) [![codeql](https://github.com/aarongeorge97/replenishment-lab/actions/workflows/codeql.yml/badge.svg)](https://github.com/aarongeorge97/replenishment-lab/actions/workflows/codeql.yml)

**When should an agent reorder stock on its own, and when should it ask a person?**

<p align="center"><img src="docs/results.svg" alt="Left: daily cost for three ordering policies on three branches; the tuned rule is cheapest on every one. Right: reviewing only unusual orders costs the same as reviewing all of them." width="100%"></p>

A small simulator of one product at one branch, with three kinds of trouble I know from running food distribution: a steady branch, a branch whose stock counts drift because staff keep changing, and a branch with an unreliable supplier. **All data is synthetic.** No real distributor, customer or product is in here.

## What it found

1. **The simple rule won.** A one-number reorder rule, tuned on past data, beat Q-learning on all three branches.
2. **Checking 4% of orders was as good as checking all of them.** When the agent sometimes adds an extra zero, a person who reads only the unusual orders gets the same cost as one who reads every order. That 4% is the steady branch and the unreliable-supplier branch. Where stock counts drift it was 10%.
3. **The light gate misses small mistakes, and they barely matter.** It catches 18% of 1.5× slips and 95% of 10× slips. The small ones it misses cost almost nothing.

### Cost a day, by policy (lower is better)

| Branch | Textbook rule | Tuned rule | Q-learning | Q-learning vs tuned (95% interval) |
|---|---:|---:|---:|---|
| stable | 26.8 | **26.2** | 31.0 | +4.8 (4.5 to 5.0) |
| high-turnover | 33.1 | **30.4** | 35.2 | +4.8 (4.5 to 5.1) |
| flaky-supplier | 44.1 | **34.6** | 46.6 | +12.0 (11.6 to 12.4) |

The textbook rule trusts the supplier's promised lead time. On the flaky branch that trust is expensive; tuning the same rule fixes most of it.

### Cost a day, with an agent that slips on 2% of orders

| Branch | No review | Review everything | Review unusual orders | Share reviewed |
|---|---:|---:|---:|---:|
| stable | 33.3 | 26.5 | **26.5** | 4% |
| high-turnover | 39.8 | 30.9 | **30.9** | 10% |
| flaky-supplier | 42.8 | 35.1 | **35.1** | 4% |

### How big is the slip? (stable branch)

| Size of slip | Caught by the light gate | Cost, no review | Cost, light gate | Cost, review all |
|---|---:|---:|---:|---:|
| 1.5× | 18% | 26.2 | 26.2 | 26.1 |
| 2× | 47% | 26.2 | 26.1 | 26.1 |
| 3× | 65% | 26.3 | 26.1 | 26.1 |
| 5× | 95% | 27.3 | 26.2 | 26.2 |
| 10× | 95% | 33.3 | 26.5 | 26.5 |

## Run it

```bash
git clone https://github.com/aarongeorge97/replenishment-lab && cd replenishment-lab
python -m replab.quick          # under a minute, noisier numbers
python -m replab.experiment     # the full run behind this page; about 2 minutes on a recent Mac
python -m unittest discover -s tests -t .
```

Python 3.10+, standard library only. 23 tests; I also injected 15 bugs into a copy, and the suite catches all 15. One survived the first time and exposed a missing empty-shelf test.

## How the comparison is kept fair

- **Paired worlds.** On a given seed every policy meets exactly the same customers.
- **Separate seeds.** Policies learn on one set of seeds and are scored on 200 others.
- **The learner gets its best shot.** 12 training runs per branch, 40,000 simulated half-years each, across three discount factors; the best run on tuning seeds is the one scored.
- **The same slips for every gate.** All three review modes face the same errors on the same days.

## What this does not show

- **Not that reinforcement learning fails at inventory.** This is one tabular learner with a coarse view of the world. Its runs varied a lot from seed to seed. A better state or a deep method may well do better.
- **Not a real branch.** One product, invented costs, and a reviewer who catches 95% of what they read without getting tired. Tired reviewers would make the case for fewer, better checks stronger, but that is a guess I have not tested.
- **The gate only knows "bigger than usual".** A wrong product, or a real spike in demand, needs a different check.

## Why I built it

At SupplyNow, agents drafted orders and a person approved them. This is the question underneath that design, in a form anyone can rerun. The approval rules themselves live in [agent-ops-contract](https://github.com/aarongeorge97/agent-ops-contract).

MIT licensed.
