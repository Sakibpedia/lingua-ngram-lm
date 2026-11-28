import math
import random
from collections import Counter, defaultdict


def train(text: str, n: int = 3, alpha: float = 0.1) -> dict:
    """Fit a character n-gram model with add-alpha smoothing."""
    if n < 1:
        raise ValueError("n must be at least 1")
    padded = "^" * (n - 1) + text + "$"
    table: dict[str, Counter[str]] = defaultdict(Counter)
    vocabulary = set(padded)
    for index in range(len(padded) - n + 1):
        context = padded[index:index + n - 1]
        table[context][padded[index + n - 1]] += 1
    return {"n": n, "alpha": alpha, "table": dict(table),
            "vocabulary": sorted(vocabulary)}


def log_probability(model: dict, context: str, character: str) -> float:
    """Return the smoothed log probability of a character given its context."""
    alpha = model["alpha"]
    vocabulary_size = len(model["vocabulary"]) + 1
    best_context = context
    while True:
        counts = model["table"].get(best_context)
        if counts:
            total = sum(counts.values())
            return math.log((counts.get(character, 0) + alpha) / (total + alpha * vocabulary_size))
        if not best_context:
            return math.log(alpha / vocabulary_size)
        best_context = best_context[1:]


def perplexity(model: dict, text: str) -> float:
    """Compute perplexity of a text under the model."""
    if not text:
        return float("inf")
    n = model["n"]
    padded = "^" * (n - 1) + text
    total = 0.0
    for index in range(n - 1, len(padded)):
        total += log_probability(model, padded[index - n + 1:index], padded[index])
    return round(math.exp(-total / len(text)), 4)


def sample(model: dict, length: int = 30, seed: int = 7) -> str:
    """Generate a reproducible character sequence from the model."""
    rng = random.Random(seed)
    context = "^" * (model["n"] - 1)
    output = []
    for _ in range(length):
        counts = model["table"].get(context, Counter())
        characters = list(counts) or model["vocabulary"]
        weights = [counts.get(character, 1) for character in characters]
        character = rng.choices(characters, weights=weights, k=1)[0]
        if character == "$":
            break
        output.append(character)
        context = (context + character)[-(model["n"] - 1):] if model["n"] > 1 else ""
    return "".join(output)
