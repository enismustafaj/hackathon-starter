"""The hackathon's accuracy rule, so local runs score the way the server does (see the team guide, "Scoring").

- Each legend symbol scores 1 - |guess - true| / true, floored at 0 (8 of 10 is 0.8, 13 of 10 is 0.7).
- A legend symbol you leave out counts as a guess of 0.
- A symbol that is not in the legend scores 0 if you count it above 0. We count it as an extra item, which is
  the stricter reading of the rule.
- When the true count is 0, only an exact 0 scores 1 (our reading: the guide gives no formula for it).
- Names are compared case-insensitively.
"""

from dataclasses import dataclass


@dataclass
class SymbolScore:
    name: str
    guess: int
    true: int | None  # None: not in the legend
    score: float


def score_symbol(guess: int, true: int) -> float:
    if true == 0:
        return 1.0 if guess == 0 else 0.0
    return max(0.0, 1 - abs(guess - true) / true)


def score_drawing(guess: dict[str, int], truth: dict[str, int]) -> list[SymbolScore]:
    guess = {k.lower(): v for k, v in guess.items()}
    truth = {k.lower(): v for k, v in truth.items()}
    scores = [
        SymbolScore(name, guess.get(name, 0), true, score_symbol(guess.get(name, 0), true))
        for name, true in truth.items()
    ]
    scores += [SymbolScore(name, n, None, 0.0) for name, n in guess.items() if name not in truth and n > 0]
    return scores


def accuracy(scores: list[SymbolScore]) -> float:
    return sum(s.score for s in scores) / len(scores) if scores else 0.0


def exact(scores: list[SymbolScore]) -> int:
    return sum(1 for s in scores if s.true is not None and s.guess == s.true)
