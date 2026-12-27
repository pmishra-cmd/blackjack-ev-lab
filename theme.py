"""Colors and drawing helpers: green felt, gold trim, red and ivory cards."""
from matplotlib.patches import Rectangle

FELT, DARK_FELT, GOLD = "#0B6B3A", "#07492A", "#F2C14E"
IVORY, RED, INK = "#FFF8E7", "#C8102E", "#1B1B1B"
MOVE_COLORS = {0: "#C8102E", 1: "#FFF8E7", 2: "#F2C14E", 3: "#6EC1E4"}   # stand, hit, double, split


def style(ax, title):
    ax.set_facecolor(DARK_FELT)
    ax.set_title(title, color=GOLD, fontsize=12, fontweight="bold", family="Georgia")
    ax.tick_params(colors=IVORY, length=0)
    ax.xaxis.label.set_color(IVORY)
    ax.yaxis.label.set_color(IVORY)
    for spine in ax.spines.values():
        spine.set_color(GOLD)


def draw_strategy(figure, tables):
    """The classic strategy card: hard hands, soft hands and pairs."""
    from engine import UPCARDS
    figure.clear()
    figure.set_facecolor(FELT)
    letters = "SHDP"
    face = lambda c: "A" if c == 1 else str(c)
    pairs = [1, 10, 9, 8, 7, 6, 5, 4, 3, 2]
    first, split = tables["first"], tables["split"]

    def pair_move(card, up):
        if split[card, up]:
            return 3
        return first[1, 12, up] if card == 1 else first[0, 2 * card, up]

    panels = [("Hard hands", [str(t) for t in range(20, 7, -1)],
               [[first[0, t, u] for u in UPCARDS] for t in range(20, 7, -1)]),
              ("Soft hands", ["A," + str(t - 11) for t in range(20, 12, -1)],
               [[first[1, t, u] for u in UPCARDS] for t in range(20, 12, -1)]),
              ("Pairs", [face(c) + "," + face(c) for c in pairs],
               [[pair_move(c, u) for u in UPCARDS] for c in pairs])]
    for i, (title, labels, grid) in enumerate(panels):
        ax = figure.add_subplot(1, 3, i + 1)
        style(ax, title)
        for r, row in enumerate(grid):
            for c, move in enumerate(row):
                ax.add_patch(Rectangle(
                    (c - .5, r - .5), 1, 1, facecolor=MOVE_COLORS[int(move)], edgecolor=DARK_FELT))
                ax.text(c, r, letters[int(move)], ha="center", va="center", fontsize=8,
                        color=IVORY if move == 0 else INK)
        ax.set_xlim(-.5, 9.5)
        ax.set_ylim(len(grid) - .5, -.5)
        ax.set_xticks(range(10), [face(u) for u in UPCARDS])
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlabel("Dealer shows")
    figure.tight_layout()


def draw_showdown(figure, scores):
    """Bar chart of the house edge. scores = {name: (mean, margin)}"""
    figure.clear()
    figure.set_facecolor(FELT)
    ax = figure.add_subplot(1, 1, 1)
    names = list(scores)
    loss = [-100 * scores[n][0] for n in names]
    bars = ax.barh(names, loss, xerr=[100 * scores[n][1] for n in names],
                   color=[GOLD, RED, "#6EC1E4", IVORY], ecolor="white", capsize=4)
    ax.bar_label(bars, [f"${x:.2f}" for x in loss], padding=8, color=IVORY)
    ax.set_xlim(min(0, min(loss) * 1.3), max(loss) * 1.2)
    ax.invert_yaxis()
    style(ax, "Who feeds the casino? Average loss per $100 opening bet")
    ax.set_xlabel("Dollars lost per $100 opening bet (lines show 95% confidence intervals)")
    figure.tight_layout()
