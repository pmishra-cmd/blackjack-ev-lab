"""
app.py - the Blackjack EV Lab table.     python app.py

Play a hand and the coach tells you exactly how much each decision cost.
"""
import random
import tkinter as tk
from tkinter import ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

import engine
from engine import D, H, NAMES, S
from theme import DARK_FELT, FELT, GOLD, INK, IVORY, RED, draw_showdown, draw_strategy

GREAT = ["The math nods politely.", "Textbook. Annoyingly textbook.", "Your older brother would never.",
         "Good news, everyone: that was correct."]
SMALL = ["Close. The casino sends a thank-you card.", "A small donation to the chandelier fund."]
BIG = ["Bold. Wrong, but bold.", "The dealer is trying not to smile.", "That is an older brother move."]


class Table:
    def __init__(self, root):
        root.title("Blackjack EV Lab")
        root.configure(bg=FELT)
        tk.Label(root, text="♠ ♥  Blackjack EV Lab  ♦ ♣", font=("Georgia", 24, "bold"), bg=FELT, fg=GOLD).pack(pady=(12, 6))
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TNotebook", background=FELT, borderwidth=0)
        style.configure("TNotebook.Tab", background=DARK_FELT, foreground=IVORY, padding=(16, 7))
        style.map("TNotebook.Tab", background=[("selected", GOLD)], foreground=[("selected", INK)])
        tabs = ttk.Notebook(root)
        tabs.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        play, card, show = (tk.Frame(tabs, bg=FELT) for _ in range(3))
        for frame, name in ((play, "Play with the coach"), (card, "Strategy card"), (show, "Showdown")):
            tabs.add(frame, text=name)

        self.canvas = tk.Canvas(play, width=860, height=390, bg=FELT, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.coach = tk.Label(play, bg=DARK_FELT, fg=IVORY, font=("Georgia", 14), pady=10, wraplength=800)
        self.coach.pack(fill="x", padx=20)
        row = tk.Frame(play, bg=FELT)
        row.pack(pady=10)
        for text, action in (("Hit", lambda: self.move(H)), ("Stand", lambda: self.move(S)),
                             ("Double", lambda: self.move(D)), ("New hand", self.deal)):
            self.button(row, text, action).pack(side="left", padx=6)
        self.stats = tk.Label(play, bg=FELT, fg=GOLD, font=("Helvetica", 13))
        self.stats.pack(pady=(0, 10))
        self.bank, self.given_up, self.choices, self.correct = 0.0, 0.0, 0, 0

        figure = Figure(figsize=(9, 4.6))
        draw_strategy(figure, engine.exact_tables())
        FigureCanvasTkAgg(figure, card).get_tk_widget().pack(fill="both", expand=True)
        tk.Label(card, text="S = stand   H = hit   D = double   P = split", bg=FELT, fg=IVORY).pack(pady=6)

        self.figure = Figure(figsize=(9, 4), facecolor=FELT)
        self.show_canvas = FigureCanvasTkAgg(self.figure, show)
        self.show_canvas.get_tk_widget().pack(fill="both", expand=True)
        self.button(show, "Everyone plays 500,000 rounds", self.showdown).pack(pady=10)
        self.deal()

    def button(self, parent, text, action):
        # Mac buttons ignore colors, so a clickable Label does the job.
        b = tk.Label(parent, text=text, bg=GOLD, fg=INK, font=("Georgia", 14, "bold"), padx=16, pady=7, cursor="hand2")
        b.bind("<Button-1>", lambda event: action())
        return b

    # ------------------------------------------------------------ the game
    def new_card(self):
        """(name, value). Every rank is equally likely, as in an infinite deck."""
        rank = random.choice("A 2 3 4 5 6 7 8 9 10 J Q K".split())
        return rank + random.choice("♠♥♦♣"), {"A": 1, "J": 10, "Q": 10, "K": 10}.get(rank) or int(rank)

    @staticmethod
    def value(cards):
        hand = (0, False)
        for _, v in cards:
            hand = engine._add(*hand, v)
        return hand

    def deal(self):
        self.you, self.dealer = [[self.new_card(), self.new_card()] for _ in range(2)]
        self.over = False
        you, dealer = self.value(self.you)[0], self.value(self.dealer)[0]
        if 21 in (you, dealer):
            pay = 0 if you == dealer else 1.5 if you == 21 else -1
            self.finish(pay, {0: "Two blackjacks. A tie, and a good story.", 1.5: "Blackjack! Pure talent. Definitely not luck.",
                              -1: "Dealer blackjack. No decision could have saved you."}[pay])
        else:
            self.coach.config(text="What is the move?")
            self.refresh()

    def move(self, choice):
        if self.over or (choice == D and len(self.you) > 2):
            return
        total, soft = self.value(self.you)
        up = self.dealer[0][1]
        options = {m: engine.exact_ev(total, soft, up, m) for m in ((S, H, D) if len(self.you) == 2 else (S, H))}
        best = max(options, key=options.get)
        cost = options[best] - options[choice]
        self.choices += 1
        self.correct += cost < 1e-9
        self.given_up += cost
        note = (random.choice(GREAT) if cost < 1e-9 else
                f"{NAMES[best]} was better by {cost:.3f} bets. " + random.choice(SMALL if cost < .05 else BIG))
        note = f"{NAMES[choice]} is worth {options[choice]:+.3f} bets. {note}"

        if choice != S:
            self.you.append(self.new_card())
        total = self.value(self.you)[0]
        bet = 2 if choice == D else 1
        if total > 21:
            return self.finish(-bet, note + f"  Bust with {total}.")
        if choice == H and total < 21:
            self.coach.config(text=note)
            return self.refresh()
        while self.value(self.dealer)[0] < 17:
            self.dealer.append(self.new_card())
        end = self.value(self.dealer)[0]
        result = bet * (1 if end > 21 or total > end else -1 if total < end else 0)
        self.finish(result, note + f"  You {total}, dealer {end}: " + ("push." if not result else f"{result:+d}."))

    def finish(self, result, text):
        self.over = True
        self.bank += result
        self.coach.config(text=text)
        self.refresh()

    # ------------------------------------------------------------ drawing
    def refresh(self):
        c = self.canvas
        c.delete("all")
        for y, name, cards, hidden in ((30, "DEALER", self.dealer, not self.over), (215, "YOU", self.you, False)):
            total, soft = self.value(cards)
            label = name if hidden else f"{name}   {'soft ' if soft else ''}{total}"
            c.create_text(40, y, text=label, anchor="w", fill=GOLD, font=("Georgia", 15, "bold"))
            for i, (face, _) in enumerate(cards):
                x, back = 40 + i * 98, hidden and i == 1
                c.create_rectangle(x + 4, y + 22, x + 88, y + 144, fill=DARK_FELT, outline="")
                c.create_rectangle(x, y + 18, x + 84, y + 140, fill=RED if back else IVORY, outline=GOLD, width=2)
                c.create_text(x + 42, y + 79, text="?" if back else face, font=("Georgia", 28, "bold"),
                              fill=GOLD if back else RED if face[-1] in "♥♦" else INK)
        accuracy = f"{self.correct / self.choices:.0%}" if self.choices else "-"
        self.stats.config(text=f"Bankroll {self.bank:+.1f} bets     Correct moves {accuracy}     "
                               f"Given up through mistakes {self.given_up:.3f} bets")

    def showdown(self):
        scores = {}
        for name, tables in engine.characters().items():
            profit = engine.simulate_rounds(tables, 500_000, seed=random.randrange(10 ** 9))
            scores[name] = (profit.mean(), 1.96 * profit.std() / 500_000 ** .5)
        draw_showdown(self.figure, scores)
        self.show_canvas.draw()


if __name__ == "__main__":
    window = tk.Tk()
    Table(window)
    window.mainloop()
