# ♠ Blackjack EV Lab

My older brother is sure he has a blackjack system. I wrote a simulator to check. He does not.

![Showdown](results/showdown.png)

## What it does
- **Learns blackjack from scratch.** It deals 376 million random hands, estimates the value of 940 possible moves, and keeps the best one. Nobody tells it the strategy.
- **Checks itself.** A second solver finds the exact answers with recursion, so simulation mistakes cannot hide.
- **Coaches you.** Play a hand and it tells you what each decision cost, with commentary.

## Results
| Question | Answer |
|---|---|
| Does the learned strategy match published basic strategy? | 339 of 340 decisions |
| The one disagreement | Soft 13 against a 5: hit instead of double. The exact solver agrees with the simulator, because I use an infinite deck and the published card assumes 4 to 8 decks |
| Average error against the exact answers | 0.002 bets |
| 95% confidence intervals that contain the exact answer | 94.2% |
| House edge with perfect play (exact) | 0.57% |

![Learned strategy](results/learned_strategy.png)

## Can counting cards beat the house?
Yes, barely. I dealt 25 million rounds from real six-deck shoes and kept the Hi-Lo count.

| Strategy | Average result per dollar bet (95% interval) |
|---|---|
| Same bet every round | -0.49% ± 0.04% |
| Bet 1 to 8 units, following the count | **+0.32% ± 0.06%** |

Each extra point of true count was worth about 0.47%. The catch is the swings: about 0.6 units of profit per 100 rounds, with a standard deviation of 2.9 units on *every* round.

![Counting](results/counting.png)

## Run it
```
pip install -r requirements.txt
python app.py        # play
python run_lab.py    # repeat the experiments (about 15 seconds)
python counting.py   # the card counting experiment
python -m pytest     # tests
```

## How it works
**Monte Carlo:** play a move many times and average the results. The error shrinks with the square root of the number of hands.
**Solving order:** a hit only ever leads to hands that were already solved, so I start at 21 and work backwards.
**Same dealer hands for every move:** comparing moves against the same luck makes the comparison less noisy.

## Limits
The coach and the learned strategy use an infinite deck; only the counting experiment uses real shoes. One split per hand, no surrender or insurance. The play tab does not offer splits. "The Older Brother" is a dramatization.
