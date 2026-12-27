"""Run every experiment and save the numbers and charts in results/.   python run_lab.py"""
import json
import time

import numpy as np
from matplotlib.figure import Figure

import engine
import theme

HANDS_PER_MOVE = 400_000
ROUNDS = 5_000_000


def main():
    start = time.time()
    print("Dealing hands until the strategy reveals itself...")
    learned, ev, se = engine.solve_monte_carlo(HANDS_PER_MOVE)
    book = engine.published_strategy()

    # 1. Does the learned strategy match the published card?
    cells = [(t, s, u) for t, s in engine.STATES for u in engine.UPCARDS if (s and 13 <= t <= 20) or (not s and 5 <= t <= 20)]
    different = []
    for t, s, u in cells:
        mine, theirs = learned["first"][int(s), t, u], book["first"][int(s), t, u]
        if mine != theirs:
            gap = engine.exact_ev(t, s, u, int(mine)) - engine.exact_ev(t, s, u, int(theirs))
            different.append({"hand": ("soft " if s else "hard ") + str(t), "dealer": u, "learned": engine.NAMES[int(mine)],
                              "published": engine.NAMES[int(theirs)], "exact_ev_gain": round(float(gap), 5)})
    split_same = int((learned["split"][1:, 1:] == book["split"][1:, 1:]).sum())

    # 2. How far is the simulation from the exact answer?
    def exact(k):
        return engine.exact_split(k[0], k[2]) if k[1] == "pair" else engine.exact_ev(*k)
    keys = [k for k in ev if k[1] == "pair" or k[0] <= 20]
    error = np.array([ev[k] - exact(k) for k in keys])
    inside = np.mean([abs(d) <= 1.96 * se[k] + 1e-12 for d, k in zip(error, keys)])

    # 3. Everybody plays the same number of rounds.
    scores = {}
    for i, (name, tables) in enumerate(engine.characters().items()):
        profit = engine.simulate_rounds(tables, ROUNDS, seed=100 + i)
        scores[name] = (float(profit.mean()), float(1.96 * profit.std() / np.sqrt(ROUNDS)))
        print(f"  {name:18s} {scores[name][0]:+.3%} per bet (+/- {scores[name][1]:.3%})  {engine.QUOTES[name]}")

    summary = {"hands_per_move": HANDS_PER_MOVE, "moves_estimated": len(ev), "total_simulated_hands": HANDS_PER_MOVE * len(ev),
               "hard_soft_cells": len(cells), "hard_soft_matching": len(cells) - len(different), "different_cells": different,
               "split_cells": 100, "split_matching": split_same,
               "mean_abs_error_vs_exact": float(np.abs(error).mean()), "max_abs_error_vs_exact": float(np.abs(error).max()),
               "share_inside_95_percent_interval": float(inside), "exact_house_edge": -engine.exact_game_ev(),
               "rounds_per_character": ROUNDS, "characters": scores}
    with open("results/summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    fig = Figure(figsize=(13, 5.5)); theme.draw_strategy(fig, learned); fig.savefig("results/learned_strategy.png", dpi=130)
    fig = Figure(figsize=(9, 4)); theme.draw_showdown(fig, scores); fig.savefig("results/showdown.png", dpi=130)
    print(json.dumps({k: v for k, v in summary.items() if k != "characters"}, indent=2))
    print(f"Finished in {time.time() - start:.0f} seconds.")


if __name__ == "__main__":
    main()
