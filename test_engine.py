import numpy as np
import pytest
import engine as e


def test_aces_switch_from_11_to_1():
    assert e._add(*e._add(0, False, 1), 6) == (17, True)
    assert e._add(17, True, 9) == (16, False)
    assert e._add(5, False, 1) == (16, True)
    t, s = e.add_card(np.array([17, 20, 10]), np.array([True, False, False]), np.array([9, 5, 1]))
    assert t.tolist() == [16, 25, 21] and s.tolist() == [False, False, True]


def test_bust_loses_even_if_dealer_busts():
    assert e.settle(np.array([22, 20, 18, 17]), np.array([25, 25, 18, 19])).tolist() == [-1, 1, 0, -1]


def test_dealer_odds_add_to_one():
    for up in e.UPCARDS:
        assert sum(e.dealer_odds(up).values()) == pytest.approx(1)


def test_simulated_dealer_matches_exact_odds():
    n = 200_000
    for up in (1, 6, 10):
        totals = np.minimum(e.play_dealer(np.random.default_rng(1), up, n), 22)
        for end, p in e.dealer_odds(up).items():
            assert (totals == end).mean() == pytest.approx(p, abs=5 * np.sqrt(p * (1 - p) / n))


def test_monte_carlo_agrees_with_exact_math():
    _, ev, se = e.solve_monte_carlo(20_000, seed=7)
    # Standing and doubling do not depend on learned play, so errors are pure luck.
    z = [(ev[k] - e.exact_ev(*k)) / se[k] for k in ev if k[1] != "pair" and k[3] in (e.S, e.D) and se[k] > 0]
    assert np.abs(z).max() < 6


def test_simulated_game_matches_exact_house_edge():
    profit = e.simulate_rounds(e.exact_tables(), 1_000_000, seed=5)
    assert abs(profit.mean() - e.exact_game_ev()) < 4 * profit.std() / 1000


def test_shoe_deals_every_card_once_and_count_ends_at_zero():
    import counting as c
    shoes = c.Shoes(np.random.default_rng(1), 3)
    dealt = np.array([shoes.draw(np.arange(3)) for _ in range(312)])
    assert (np.sort(dealt[:, 0]) == np.sort(c.FULL_SHOE)).all() and (shoes.count == 0).all()


def test_six_deck_edge_is_close_to_infinite_deck():
    import counting as c
    _, profit = c.run(20_000, 1, seed=1)
    assert abs(profit.mean() - e.exact_game_ev()) < .002 + 4 * profit.std() / np.sqrt(len(profit))
