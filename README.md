# lingua-ngram-lm

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> Character n-gram language model with smoothing, perplexity and seeded sampling.

Part of [**Lingua Lab**](https://github.com/Sakibpedia/lingua-lab) — a family of small,
dependency-free analytical-linguistics libraries by [S M Nazmuz Sakib](https://github.com/Sakibpedia).

## Install

```bash
pip install -e .
```

No runtime dependencies — standard library only.

## Usage

```python
from lingua_ngram_lm import train, perplexity, sample

model = train("the quick brown fox. " * 5)
print(perplexity(model, "the quick brown fox"))
print(sample(model, 30, seed=7))
```

## Design notes

Contexts of length n-1 are counted from the training text. Unseen contexts back off to shorter suffixes, and sampling uses a seeded generator for reproducibility.

## Testing

```bash
pip install -e ".[dev]"
pytest
```

6 tests included.

## License

MIT © S M Nazmuz Sakib (2026).
