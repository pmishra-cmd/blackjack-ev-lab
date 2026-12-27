"""
engine.py - the math behind the Blackjack EV Lab. No graphics here.

Rules: infinite deck, dealer stands on all 17s and peeks for blackjack,
blackjack pays 3:2, double any first two cards (also after a split),
split once, split aces get one card each. No surrender, no insurance.

Two independent ways to answer "what is this move worth?":
    1. solve_monte_carlo() - deal a huge number of random hands and average
    2. exact_*()           - work out the probabilities with recursion
If the two disagree, there is a bug. That is the point of having both.

A hand is described by two things:
    total - its best value (an ace counts 11 when that does not bust)
    soft  - True if an ace is currently counted as 11
"""
from functools import lru_cache

import numpy as np

CARDS = np.arange(1, 11)                      # 1 = ace, 10 = 10/J/Q/K
PROBS = np.array([1 / 13] * 9 + [4 / 13])     # four ranks are worth ten
UPCARDS = [2, 3, 4, 5, 6, 7, 8, 9, 10, 1]     # the order used on strategy cards
S, H, D, P = 0, 1, 2, 3
NAMES = {S: "Stand", H: "Hit", D: "Double", P: "Split"}

# Order to solve hands in. A hit only leads to hands that come EARLIER in this
# list, so the best way to finish the hand is always known already.
STATES = ([(t, False) for t in range(21, 10, -1)]
          + [(t, True) for t in range(21, 11, -1)]
          + [(t, False) for t in range(10, 3, -1)])


# ---------------------------------------------------------------- the cards
def draw(rng, n):
    """Draw n random card values."""
    return rng.choice(CARDS, size=n, p=PROBS)


def add_card(total, soft, card):
    """Add a card to a hand. Works on single numbers and on numpy arrays."""
    raw = total - 10 * np.asarray(soft, dtype=int) + card     # count aces as 1
    new_soft = (np.asarray(soft) | (np.asarray(card) == 1)) & (raw <= 11)
    return raw + 10 * new_soft, new_soft


def play_dealer(rng, up, n):
    """Dealer's final totals for n hands, given that there is no dealer blackjack."""
    blocked = {1: 10, 10: 1}.get(up)          # this hole card would make blackjack
    p = np.where(CARDS == blocked, 0, PROBS)
    total, soft = add_card(*add_card(np.zeros(n, int), np.zeros(n, bool), up),
                           rng.choice(CARDS, size=n, p=p / p.sum()))
    return finish_dealer(rng, total, soft)


def finish_dealer(rng, total, soft):
    total, soft = total.copy(), soft.copy()
    while (live := np.flatnonzero(total < 17)).size:
        total[live], soft[live] = add_card(total[live], soft[live], draw(rng, live.size))
    return total


def settle(player, dealer):
    """+1 win, 0 push, -1 loss. A busted player loses even if the dealer busts."""
    result = np.where(dealer > 21, 1, np.sign(player - dealer))
    return np.where(player > 21, -1, result)


# ------------------------------------------------------- Monte Carlo solver
def play_out(rng, total, soft, up, hit_table):
    """Keep hitting for as long as hit_table says so. up can be a number or array."""
    total, soft = total.copy(), soft.copy()
    up = np.broadcast_to(up, total.shape)
    while True:
        live = np.flatnonzero(total <= 21)
        live = live[hit_table[soft[live].astype(int), total[live], up[live]]]
        if not live.size:
            return total
        total[live], soft[live] = add_card(total[live], soft[live], draw(rng, live.size))


def new_tables():
    return {"first": np.zeros((2, 22, 11), int),       # best move with two cards
            "hit": np.zeros((2, 22, 11), bool),        # later on: hit or stand?
            "split": np.zeros((11, 11), bool)}         # [pair card, upcard]


def solve_monte_carlo(n=100_000, seed=3000):
    """
    Learn the best strategy only from simulated hands.
    Returns (tables, ev, se): ev and se hold the estimated value and standard
    error of each move, stored under (total, soft, up, move).
    """
    rng = np.random.default_rng(seed)
    tables, ev, se = new_tables(), {}, {}

    def record(key, payoff):
        ev[key], se[key] = payoff.mean(), payoff.std(ddof=1) / np.sqrt(n)

    for up in UPCARDS:
        dealer = play_dealer(rng, up, n)     # same dealer hands for every move = fairer comparison
        for total, soft in STATES:
            start = np.full(n, total), np.full(n, soft)
            after = add_card(*start, draw(rng, n))
            record((total, soft, up, S), settle(start[0], dealer))
            record((total, soft, up, H), settle(play_out(rng, *after, up, tables["hit"]), dealer))
            record((total, soft, up, D), 2 * settle(after[0], dealer))
            values = [ev[total, soft, up, m] for m in (S, H, D)]
            tables["hit"][int(soft), total, up] = values[H] > values[S]
            tables["first"][int(soft), total, up] = int(np.argmax(values))

        for card in range(1, 11):            # pairs: value of splitting
            one = add_card(np.zeros(n, int), np.zeros(n, bool), card)
            total, soft = add_card(*one, draw(rng, n))
            if card == 1:
                payoff = settle(total, dealer)
            else:
                double = tables["first"][soft.astype(int), total, up] == D
                doubled, _ = add_card(total, soft, draw(rng, n))
                normal = play_out(rng, total, soft, up, tables["hit"])
                payoff = np.where(double, 2 * settle(doubled, dealer), settle(normal, dealer))
            pair_total, pair_soft = add_card(*add_card(0, False, card), card)
            key = (int(pair_total), bool(pair_soft), up)
            record((card, "pair", up, P), 2 * payoff)
            tables["split"][card, up] = ev[card, "pair", up, P] > max(ev[(*key, m)] for m in (S, H, D))
    return tables, ev, se


# ------------------------------------------------- exact answers (no luck)
def _add(total, soft, card):
    raw = total - 10 * soft + card
    new_soft = (soft or card == 1) and raw <= 11
    return raw + 10 * new_soft, new_soft


DECK = [(c, 4 / 13 if c == 10 else 1 / 13) for c in range(1, 11)]


@lru_cache(None)
def _dealer_from(total, soft):
    if total >= 17:
        return {min(total, 22): 1.0}         # 22 means "bust"
    out = {}
    for card, p in DECK:
        for end, q in _dealer_from(*_add(total, soft, card)).items():
            out[end] = out.get(end, 0) + p * q
    return out


@lru_cache(None)
def dealer_odds(up):
    """Exact chance of each dealer total, given no dealer blackjack."""
    blocked = {1: 10, 10: 1}.get(up)
    allowed = [(c, p) for c, p in DECK if c != blocked]
    scale, out = sum(p for _, p in allowed), {}
    for card, p in allowed:
        for end, q in _dealer_from(*_add(*_add(0, False, up), card)).items():
            out[end] = out.get(end, 0) + p / scale * q
    return out


@lru_cache(None)
def exact_ev(total, soft, up, move):
    """Exact value, in bets, of standing, hitting or doubling."""
    if total > 21:
        return -1.0
    if move == S:
        return sum(p * (1 if d > 21 or total > d else -1 if total < d else 0)
                   for d, p in dealer_odds(up).items())
    nxt = [(_add(total, soft, c), p) for c, p in DECK]
    if move == D:
        return 2 * sum(p * exact_ev(t, s, up, S) for (t, s), p in nxt)
    return sum(p * max(exact_ev(t, s, up, S), exact_ev(t, s, up, H) if t < 21 else -1) for (t, s), p in nxt)


def exact_best(total, soft, up):
    """(best move, its value) for a two-card hand, ignoring splits."""
    values = {m: exact_ev(total, soft, up, m) for m in (S, H, D)}
    move = max(values, key=values.get)
    return move, values[move]


@lru_cache(None)
def exact_split(card, up):
    one = _add(0, False, card)
    value = 0
    for c, p in DECK:
        hand = _add(*one, c)
        value += p * (exact_ev(*hand, up, S) if card == 1 else exact_best(*hand, up)[1])
    return 2 * value


def exact_tables():
    tables = new_tables()
    for up in UPCARDS:
        for total, soft in STATES:
            tables["first"][int(soft), total, up] = exact_best(total, soft, up)[0]
            tables["hit"][int(soft), total, up] = exact_ev(total, soft, up, H) > exact_ev(total, soft, up, S)
        for card in range(1, 11):
            pair = _add(*_add(0, False, card), card)
            tables["split"][card, up] = exact_split(card, up) > exact_best(*pair, up)[1]
    return tables


def exact_game_ev():
    """Average result per round with perfect play. Negative = the house wins."""
    total_ev = 0
    for up, pu in DECK:
        p_dealer_bj = {1: 4 / 13, 10: 1 / 13}.get(up, 0)
        for a, pa in DECK:
            for b, pb in DECK:
                hand = _add(*_add(0, False, a), b)
                if hand[0] == 21:
                    value = (1 - p_dealer_bj) * 1.5
                else:
                    best = exact_best(*hand, up)[1]
                    if a == b:
                        best = max(best, exact_split(a, up))
                    value = (1 - p_dealer_bj) * best - p_dealer_bj
                total_ev += pu * pa * pb * value
    return total_ev


# --------------------------------------------- the card printed in casinos
def published_strategy():
    """Published basic strategy for 4-8 decks, dealer stands on soft 17, double after split."""
    t = new_tables()
    first, split = t["first"], t["split"]
    first[0, :12, :] = H
    first[0, 9, 3:7] = D
    first[0, 10, 2:10] = D
    first[0, 11, 2:11] = D
    first[0, 12:17, :] = H
    first[0, 12, 4:7] = S
    first[0, 13:17, 2:7] = S
    first[1, 12:18, :] = H
    first[1, 13:15, 5:7] = D
    first[1, 15:17, 4:7] = D
    first[1, 17, 3:7] = D
    first[1, 18, 3:7] = D
    first[1, 18, [9, 10, 1]] = H
    t["hit"][:] = first != S
    t["hit"][1, 18, 3:7] = False             # soft 18: stand when doubling is not possible
    for card, last in ((2, 7), (3, 7), (6, 6), (7, 7)):
        split[card, 2:last + 1] = True
    split[4, 5:7] = True
    split[9, [2, 3, 4, 5, 6, 8, 9]] = True
    split[[1, 8], :] = True
    split[:, 0] = False
    return t


# ----------------------------------------------------------- whole rounds
def simulate_rounds(tables, n, seed=0):
    """Play n full rounds with one bet each. Returns the profit of every round."""
    rng = np.random.default_rng(seed)
    a, b, up, hole = (draw(rng, n) for _ in range(4))
    zero = np.zeros(n, int), np.zeros(n, bool)
    one = add_card(*zero, a)
    total, soft = add_card(*one, b)
    d_total, d_soft = add_card(*add_card(*zero, up), hole)
    dealer_bj, player_bj = d_total == 21, total == 21
    dealer = finish_dealer(rng, d_total, d_soft)

    splitting = (a == b) & tables["split"][a, up] & ~dealer_bj
    whole, halves = np.flatnonzero(~splitting), np.flatnonzero(splitting)
    rows = np.concatenate([whole, halves, halves])       # a split makes two hands
    s_total, s_soft = add_card(one[0][rows], one[1][rows], draw(rng, rows.size))
    total = np.where(splitting[rows], s_total, total[rows])
    soft = np.where(splitting[rows], s_soft, soft[rows])
    split_aces = splitting[rows] & (a[rows] == 1)
    u = up[rows]

    double = (tables["first"][soft.astype(int), total, u] == D) & ~split_aces
    final = total.copy()
    final[double] = add_card(total[double], soft[double], draw(rng, double.sum()))[0]
    normal = ~double & ~split_aces
    final[normal] = play_out(rng, total[normal], soft[normal], u[normal], tables["hit"])
    result = settle(final, dealer[rows]) * np.where(double, 2, 1)
    profit = np.bincount(rows, weights=result, minlength=n)

    profit[player_bj] = 1.5
    profit[dealer_bj] = -1.0
    profit[dealer_bj & player_bj] = 0.0
    return profit


# ----------------------------------------------------------- the opponents
def characters():
    """Everyone at the table. Each one is just a different set of tables."""
    def simple(hard_stand, soft_stand):
        t = new_tables()
        t["hit"][0, :hard_stand] = True
        t["hit"][1, :soft_stand] = True
        t["first"][t["hit"]] = H
        return t

    brother = simple(16, 17)                 # "sixteen is basically seventeen"
    brother["first"][0, 10:12, :] = D        # doubles 10 and 11 no matter what
    brother["split"][[1, 8, 10], :] = True   # and always splits tens
    return {"The Textbook": published_strategy(),
            "The Older Brother": brother,
            "The Copycat": simple(17, 17),
            "The Scaredy Cat": simple(12, 18)}


QUOTES = {"The Textbook": "Plays the published card. No fun at parties, loses the least.",
          "The Older Brother": "Doubles on vibes, splits tens, says he has a system.",
          "The Copycat": "Does exactly what the dealer does.",
          "The Scaredy Cat": "Never, ever risks a bust."}
