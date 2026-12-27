"""
counting.py - can you beat the casino by counting cards?     python counting.py

engine.py uses an infinite deck, where counting is useless. Here we deal from a
real six-deck shoe. The Hi-Lo count adds 1 for each 2-6 seen and subtracts 1 for
each ten or ace. A high count means the cards left are good for the player.
True count = running count / decks left.

Thousands of shoes are dealt at once: each row of `shoe` is one shuffled shoe.
"""
import json
import time

import numpy as np

import engine as e

DECKS, CUT = 6, 0.75                       # shuffle after 75% of the shoe is dealt
FULL_SHOE = np.repeat(np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 10], dtype=np.int8), 4 * DECKS)
HI_LO = np.array([0, -1, 1, 1, 1, 1, 1, 0, 0, 0, -1])      # index = card value


class Shoes:
    def __init__(self, rng, n):
        self.cards = rng.permuted(np.tile(FULL_SHOE, (n, 1)), axis=1)
        self.next = np.zeros(n, int)
        self.count = np.zeros(n, int)

    def draw(self, rows):
        """Next card from each listed shoe. A shoe may appear only once in rows."""
        card = self.cards[rows, self.next[rows]].astype(int)
        self.next[rows] += 1
        self.count[rows] += HI_LO[card]
        return card

    def true_count(self):
        return self.count / ((len(FULL_SHOE) - self.next) / 52)


def hit_while(shoes, rows, total, soft, wants_card):
    total, soft = total.copy(), soft.copy()
    while (live := np.flatnonzero(wants_card(total, soft))).size:
        total[live], soft[live] = e.add_card(total[live], soft[live], shoes.draw(rows[live]))
    return total


def play_hand(shoes, rows, total, soft, up, t):
    """Play basic strategy to the end. Returns final totals and bet sizes (1 or 2)."""
    double = t["first"][soft.astype(int), total, up] == e.D
    final = total.copy()
    final[double] = e.add_card(total[double], soft[double], shoes.draw(rows[double]))[0]
    n = ~double
    u = up[n]
    final[n] = hit_while(shoes, rows[n], total[n], soft[n],
                         lambda a, s: (a <= 21) & t["hit"][s.astype(int), np.minimum(a, 21), u])
    return final, np.where(double, 2, 1)


def play_round(shoes, rows, t):
    """One round for each listed shoe. Returns profit for a bet of 1."""
    n = rows.size
    a, up, b, hole = (shoes.draw(rows) for _ in range(4))
    one = e.add_card(np.zeros(n, int), np.zeros(n, bool), a)
    total, soft = e.add_card(*one, b)
    dealer, d_soft = e.add_card(*e.add_card(np.zeros(n, int), np.zeros(n, bool), up), hole)
    player_bj, dealer_bj = total == 21, dealer == 21
    profit = np.where(player_bj, 1.5, 0.0)
    profit[dealer_bj] = np.where(player_bj[dealer_bj], 0, -1)

    playing = ~player_bj & ~dealer_bj
    split = playing & (a == b) & t["split"][a, up]
    hands = []                                       # (which rounds, final totals, bets)
    i = np.flatnonzero(playing & ~split)
    hands.append((i, *play_hand(shoes, rows[i], total[i], soft[i], up[i], t)))
    for _ in range(2):                               # a split makes two hands, played in turn
        i = np.flatnonzero(split)
        h = e.add_card(one[0][i], one[1][i], shoes.draw(rows[i]))
        aces = a[i] == 1
        final, bet = h[0].copy(), np.ones(i.size, int)
        k = np.flatnonzero(~aces)
        final[k], bet[k] = play_hand(shoes, rows[i][k], h[0][k], h[1][k], up[i][k], t)
        hands.append((i, final, bet))

    i = np.flatnonzero(playing)
    dealer[i] = hit_while(shoes, rows[i], dealer[i], d_soft[i], lambda x, s: x < 17)
    for i, final, bet in hands:
        profit[i] += bet * e.settle(final, dealer[i])
    return profit


def run(n_shoes=50_000, batches=12, seed=3000):
    """Returns (true count before each round, profit of that round for a bet of 1)."""
    rng, t = np.random.default_rng(seed), e.published_strategy()
    counts, profits = [], []
    for _ in range(batches):
        shoes = Shoes(rng, n_shoes)
        while (rows := np.flatnonzero(shoes.next < CUT * len(FULL_SHOE))).size:
            counts.append(shoes.true_count()[rows].astype(np.float32))
            profits.append(play_round(shoes, rows, t).astype(np.float32))
    return np.concatenate(counts), np.concatenate(profits)


def bet_size(true_count, biggest=8):
    """Bet 1 when the count is poor, and more as it improves, up to `biggest`."""
    return np.clip(np.floor(true_count) * 2, 1, biggest)


def average(x):
    return float(x.mean(dtype=float)), float(1.96 * x.std(dtype=float) / np.sqrt(len(x)))


def main():
    start = time.time()
    tc, profit = run()
    bets = bet_size(tc)
    won = bets * profit
    ratio = float(won.sum(dtype=float) / bets.sum(dtype=float))
    margin = float(1.96 * (won - ratio * bets).std(dtype=float) / np.sqrt(len(won)) / bets.mean(dtype=float))
    by_count = {int(c): average(profit[np.floor(tc) == c]) for c in range(-5, 7)}
    levels = np.array(list(by_count))
    slope = float(np.polyfit(levels, [v[0] for v in by_count.values()], 1)[0])
    out = {"rounds": len(profit), "flat_bet_edge": average(profit), "counting_edge_per_dollar_bet": [ratio, margin],
           "average_bet": float(bets.mean(dtype=float)), "edge_gained_per_true_count": slope,
           "std_per_round_counting": float(won.std(dtype=float)), "profit_per_100_rounds": 100 * average(won)[0], "edge_by_true_count": by_count}
    with open("results/counting.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=1), f"\n{time.time() - start:.0f} s")

    from matplotlib.figure import Figure
    import theme
    fig = Figure(figsize=(9, 4), facecolor=theme.FELT)
    ax = fig.add_subplot()
    means = [100 * v[0] for v in by_count.values()]
    ax.bar(levels, means, yerr=[100 * v[1] for v in by_count.values()], ecolor="white", capsize=3,
           color=[theme.GOLD if x > 0 else theme.RED for x in means])
    ax.axhline(0, color=theme.IVORY, linewidth=.8)
    ax.set_xticks(levels)
    theme.style(ax, "The higher the count, the better for you")
    ax.set_xlabel("True count before the bet (rounded down)")
    ax.set_ylabel("Average result (% of bet)")
    fig.tight_layout()
    fig.savefig("results/counting.png", dpi=130)


if __name__ == "__main__":
    main()
