# PuriPyts

A data-cleaning library for pandas DataFrames, built for our OOP final project.

The short version of why this exists: most "data cleaning" packages are thin
wrappers around things pandas already does (`.drop_duplicates()`,
`.fillna()`, `.quantile()`...). We wanted something we could actually explain
line-by-line if our instructor asked "how does this work under the hood?",
so almost every cleaner in here is built on an algorithm we wrote ourselves
instead of calling the pandas one-liner. We also kept (and rebuilt) our
undo/replay/diff history system from the previous version, because that part
genuinely isn't something we found in other cleaning libraries.

## What's actually different here

| Instead of...                          | We wrote...                                                              |
|-----------------------------------------|---------------------------------------------------------------------------|
| `df.drop_duplicates()`                  | fuzzy matching with our own Levenshtein + Jaccard implementation, so `"Ana Cruz"` and `"ana cruz "` count as duplicates even without being byte-identical |
| manually fixing category typos          | `CategoryNormalizer` clusters messy spellings (`"N/A"`, `"n/a"`, `"Not Applicable"`...) and figures out the most common one automatically |
| `df.quantile()` / `df.std()`            | our own percentile (linear interpolation), mean, and std functions, used by the outlier detectors |
| guessing `MM/DD` vs `DD/MM`             | `DateAmbiguityScanner` flags dates that are *genuinely* unresolvable instead of silently picking one |
| `ftfy` (a whole library) for mojibake   | a scaled-down version of the same idea: try re-encoding, score how "broken" the text looks, keep whichever is cleaner |
| `re.sub('<[^>]+>', '', text)` for HTML  | a hand-written character state machine, because that regex breaks the moment an attribute contains a `>` (e.g. `<a title="click -> here">`) |

None of this is meant to replace pandas - we're not reimplementing a
DataFrame. It's specifically the *cleaning logic* that's hand-rolled.

## Features

**Structured data**
- `NearDuplicateDetector` - fuzzy duplicate detection (not just exact matches)
- `CategoryNormalizer` - auto-clusters messy category spellings into one canonical value
- `IQROutlierDetector` / `ZScoreOutlierDetector` - two different outlier strategies, same interface
- `MissingValueImputer` - mean/median/mode/constant/drop, computed by hand
- `DateAmbiguityScanner` - flags dates where the format genuinely can't be determined

**Unstructured text**
- `MojibakeFixer` - repairs "cafÃ©"-style encoding mistakes
- `MarkupStripper` - strips HTML tags/comments/scripts/styles without a naive regex

**Pipelines & history**
- `CleaningPipeline` - chain cleaners together, get one combined report
- `CleaningHistory` - everything a pipeline does, plus `undo_last()`,
  `undo_to(step)`, `replay()` on new data, and `diff()` against another
  history

**Utility**
- `StringMatcher` - the fuzzy-matching engine the cleaners above are built on top of (composition, not inheritance)
- `CleaningReport` - the step-by-step log every pipeline run produces

## Installation

```bash
git clone https://github.com/marilaoharietteedelweiss-29/PuriPyts.git
cd PuriPyts
pip install -e .
```

## Quick start

```python
import pandas as pd
from puripyts import CleaningPipeline, NearDuplicateDetector, MissingValueImputer, IQROutlierDetector

df = pd.read_csv("data/sample_messy.csv", keep_default_na=False, na_values=[""])

pipeline = CleaningPipeline([
    NearDuplicateDetector(subset=["name"], threshold=0.85),
    IQROutlierDetector(columns=["score"]),
    MissingValueImputer(strategy="median", columns=["age", "score"]),
])

clean_df = pipeline.run(df)
print(pipeline.report)
```

Want undo/replay instead of a one-shot pipeline? Swap in `CleaningHistory`
and use `.apply()` instead of building the whole list up front:

```python
from puripyts import CleaningHistory

history = CleaningHistory()
history.apply(NearDuplicateDetector(subset=["name"], threshold=0.85), df)
history.apply(MissingValueImputer(strategy="median", columns=["age", "score"]))

history.undo_last()        # back out the last step
history.replay(other_df)   # run the exact same steps on a different DataFrame
```

See `demo.py` for a full tour, and `examples/` for each feature on its own:

- [`examples/01_structured_cleaners.py`](examples/01_structured_cleaners.py)
- [`examples/02_pipeline_and_report.py`](examples/02_pipeline_and_report.py)
- [`examples/03_history_undo_replay_diff.py`](examples/03_history_undo_replay_diff.py)
- [`examples/04_unstructured_text_cleaning.py`](examples/04_unstructured_text_cleaning.py)
- [`examples/05_custom_cleaner.py`](examples/05_custom_cleaner.py)

## Class design

```
BaseCleaner (ABC)
 ├── NearDuplicateDetector     ──uses──> StringMatcher
 ├── CategoryNormalizer        ──uses──> StringMatcher
 ├── OutlierDetector (ABC)
 │    ├── IQROutlierDetector
 │    └── ZScoreOutlierDetector
 ├── MissingValueImputer
 ├── DateAmbiguityScanner
 ├── MojibakeFixer
 └── MarkupStripper

CleaningPipeline          ──has-many──> BaseCleaner, ──has-one──> CleaningReport
 └── CleaningHistory (extends CleaningPipeline)
      └── ──has-many──> CleaningStep ──wraps──> BaseCleaner
```

## Where the OOP requirements show up

| Requirement       | Where |
|--------------------|-------|
| 3+ classes          | 15 classes across the package |
| Encapsulation       | every cleaner keeps its settings in `_private` attributes behind read-only `@property` getters, with validation in the constructor |
| Inheritance         | `OutlierDetector` → `IQROutlierDetector` / `ZScoreOutlierDetector`; every cleaner → `BaseCleaner`; `CleaningHistory` → `CleaningPipeline` |
| Polymorphism        | `CleaningPipeline.run()` calls `.clean(df)` on whatever cleaner it's holding without caring which subclass it is; `OutlierDetector._bounds()` is overridden differently by each subclass (template method) |
| 3+ dunder methods   | `__repr__`, `__eq__`, `__call__`, `__len__`, `__iter__`, `__getitem__`, `__add__`, `__str__` across the classes |
| Composition         | `NearDuplicateDetector` / `CategoryNormalizer` *have a* `StringMatcher`; `CleaningPipeline` *has a* `CleaningReport`; `CleaningHistory` *has many* `CleaningStep` |
| 5+ useful methods   | every class has several beyond `__init__` - see the examples |

## Project structure

```
PuriPyts/
├── src/
│   └── puripyts/
│       ├── __init__.py
│       ├── base.py          # BaseCleaner
│       ├── matching.py      # StringMatcher (Levenshtein + Jaccard)
│       ├── duplicates.py    # NearDuplicateDetector
│       ├── categories.py    # CategoryNormalizer
│       ├── outliers.py      # OutlierDetector, IQR/ZScore
│       ├── missing.py       # MissingValueImputer
│       ├── dates.py         # DateAmbiguityScanner
│       ├── encoding.py      # MojibakeFixer
│       ├── markup.py        # MarkupStripper
│       ├── pipeline.py      # CleaningPipeline
│       ├── history.py       # CleaningHistory, CleaningStep
│       └── report.py        # CleaningReport
├── tests/                   # pytest, one file per module
├── examples/                # 01-05, one per feature area
├── data/                    # sample CSV + HTML used by the demos
├── demo.py
├── pyproject.toml
└── README.md
```

We're using the `src/` layout (package code lives under `src/puripyts/`,
not directly at the repo root) since that's the layout PyPI's own
packaging guide recommends - it stops the tests from accidentally importing
the package straight out of the working directory instead of the installed
one.

## Running the tests

```bash
pip install -e ".[dev]"   # or: pip install -r requirements-dev.txt
pytest -q
```

## Contributors

- Hariette Edelweiss Marilao (DS2B-G4, group leader)
- Nyljohn R. Abalde
- Vince Reyland C. Valmoria
- Joven P. Cabañez

## License

MIT - see [LICENSE](LICENSE).
