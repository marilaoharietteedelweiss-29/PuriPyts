# PuriPyts

**A Python library that purifies messy data.**

PuriPyts is an object-oriented data cleaning library for pandas DataFrames. It handles missing values, duplicate rows, outliers, and messy text through reusable cleaner classes that can be used on their own or chained together in a single pipeline, with a report that shows exactly what changed.

---

## Features

- **Missing value handling:** fill or drop missing values.
- **Duplicate removal:** remove repeated rows.
- **Outlier handling:** detect and remove or cap extreme values.
- **Text normalization:** fix spacing and letter case in text.
- **Cleaning pipeline and report:** run cleaners in order and summarize the changes.

---

## Installation

From PyPI:

```bash
pip install puripyts
```

From source:

```bash
git clone https://github.com/marilaoharietteedelweiss-29/PuriPyts.git
cd PuriPyts
pip install -r requirements.txt   # or: pip install -e .
```

**Requirements:** Python 3.8+, pandas, numpy

---

## Quick Start

```python
import pandas as pd
from puripyts import (CleaningPipeline, MissingValueHandler,
                      DuplicateRemover, OutlierHandler, TextNormalizer)

df = pd.read_csv("your_data.csv")

pipeline = CleaningPipeline()
pipeline.add(TextNormalizer(columns=["city"], case="title"))
pipeline.add(DuplicateRemover(subset=["name", "city"]))
pipeline.add(OutlierHandler(method="iqr", action="remove"))
pipeline.add(MissingValueHandler(strategy="median"))

clean_df = pipeline.run(df)
print(pipeline.report)
```

Output:

```
Cleaning Report
------------------------------------------------------------
1. TextNormalizer        Normalized 9 text value(s)
2. DuplicateRemover      Removed 1 duplicate row(s)
3. OutlierHandler        Removed 1 row(s) with outliers (iqr)
4. MissingValueHandler   Filled 3 missing value(s) using 'median'
------------------------------------------------------------
Rows: 10 -> 8
```

---

## Usage

Every cleaner has a `clean(df)` method that returns a cleaned **copy** of your data. Your original DataFrame is never changed.

### MissingValueHandler

```python
from puripyts import MissingValueHandler

handler = MissingValueHandler(strategy="mean")
print(handler.count_missing(df))   # missing values per column
clean_df = handler.clean(df)
```

| Strategy | What it does |
|---|---|
| `"mean"` | Fills numeric columns with the column mean |
| `"median"` | Fills numeric columns with the column median |
| `"mode"` | Fills any column with its most common value |
| `"constant"` | Fills with `fill_value` (required) |
| `"drop"` | Removes rows with missing values |

Use `columns=["age", "score"]` to clean only specific columns.

### DuplicateRemover

```python
from puripyts import DuplicateRemover

remover = DuplicateRemover(subset=["name"], keep="first")
print(remover.find_duplicates(df))  # preview duplicates
clean_df = remover.clean(df)
```

- `subset`: columns to compare (default: all columns)
- `keep`: `"first"`, `"last"`, or `False` to remove every copy

### OutlierHandler

```python
from puripyts import OutlierHandler

handler = OutlierHandler(method="iqr", action="cap")
print(handler.detect(df))               # True where a value is an outlier
print(handler.get_bounds(df["score"]))  # (lower, upper) limits
clean_df = handler.clean(df)
```

- `method`: `"iqr"` (default threshold 1.5) or `"zscore"` (default threshold 3.0)
- `threshold`: how strict detection is
- `action`: `"remove"` drops outlier rows, `"cap"` replaces outliers with the nearest limit

### TextNormalizer

```python
from puripyts import TextNormalizer

normalizer = TextNormalizer(columns=["city"], case="title")
clean_df = normalizer.clean(df)
# "  CEBU   city " -> "Cebu City"
```

- `case`: `"lower"`, `"upper"`, `"title"`, or `None` to keep the original case
- `strip_spaces(series)` fixes spacing only, without changing case

### CleaningPipeline and CleaningReport

```python
from puripyts import (CleaningPipeline, DuplicateRemover,
                      MissingValueHandler, TextNormalizer)

pipeline = CleaningPipeline([DuplicateRemover(), MissingValueHandler()])
pipeline = pipeline + TextNormalizer()   # add a cleaner with +

clean_df = pipeline.run(df)
print(len(pipeline))                     # 3
print(pipeline.report)                   # readable summary
print(pipeline.report.summary())         # summary as a DataFrame
```

---

## Running the Demos

```bash
python demo.py                                # quick tour of everything
python examples/01_individual_cleaners.py     # every strategy and option of each cleaner
python examples/02_pipeline_and_report.py     # pipeline, report, and saving the result
python examples/03_custom_cleaner.py          # write your own cleaner by inheriting BaseCleaner
python examples/04_error_handling.py          # what happens when you pass bad input
```

The scripts use the sample file `data/sample_messy.csv`.

---

## Running the Tests

```bash
pip install -r requirements-dev.txt
pytest                      # run all tests
pytest --cov=puripyts       # with a coverage report
```

The test suite has one file per class (`tests/test_missing.py`, `tests/test_outliers.py`, ...), integration tests that run the full pipeline on a CSV file, and smoke tests that run every demo script.

---

## Extending PuriPyts

Add a new cleaner by inheriting from `BaseCleaner` and overriding `clean()`. It then works in a `CleaningPipeline` with no other changes. See `examples/03_custom_cleaner.py`.

```python
from puripyts import BaseCleaner

class ColumnDropper(BaseCleaner):
    def __init__(self, columns):
        super().__init__()
        self._columns = list(columns)

    def _params(self):
        return {"columns": self._columns}

    def clean(self, df):
        self._check_df(df)
        self._record(len(self._columns), f"Dropped {self._columns}")
        return df.drop(columns=self._columns)
```

---

## Class Design

```
                 BaseCleaner (abstract)
                         ▲
     ┌──────────────┬────┴─────────┬──────────────┐
MissingValue   Duplicate      Outlier        Text
Handler        Remover        Handler        Normalizer

CleaningPipeline ◆── contains ──> BaseCleaner (1..*)
CleaningPipeline ◆── has ───────> CleaningReport
```

| OOP Concept | How PuriPyts Applies It |
|---|---|
| **Encapsulation** | Protected attributes (`_strategy`, `_log`, ...) read through `@property` accessors |
| **Inheritance** | All four cleaners extend the abstract `BaseCleaner` |
| **Polymorphism** | Each cleaner overrides `clean()`; the pipeline runs any cleaner the same way; `+` is overloaded |
| **Dunder methods** | `__repr__`, `__eq__`, `__call__`, `__add__`, `__len__`, `__iter__`, `__getitem__`, `__str__` |
| **Composition** | `CleaningPipeline` contains cleaners and a `CleaningReport` |

---

## Project Structure

```
PuriPyts/
├── puripyts/
│   ├── __init__.py      # package exports and version
│   ├── base.py          # BaseCleaner (abstract parent class)
│   ├── missing.py       # MissingValueHandler
│   ├── duplicates.py    # DuplicateRemover
│   ├── outliers.py      # OutlierHandler
│   ├── text.py          # TextNormalizer
│   ├── pipeline.py      # CleaningPipeline
│   └── report.py        # CleaningReport
├── tests/               # pytest unit, integration, and smoke tests
├── examples/            # demonstration scripts
├── data/
│   └── sample_messy.csv # sample dataset used by the demos
├── demo.py
├── pyproject.toml       # package metadata and pytest settings
├── requirements.txt
├── requirements-dev.txt
├── LICENSE
└── README.md
```

---

## Contributors

**Group 4, DS2B**

| Member | Role |
|---|---|
| Hariette Edelweiss Marilao | Group Leader: BaseCleaner, CleaningPipeline, CleaningReport |
| Nyljohn R. Abalde | Developer: MissingValueHandler, DuplicateRemover |
| Vince Reyland C. Valmoria | Developer: OutlierHandler, TextNormalizer |
| Joven P. Cabañez | Documentation: UML diagram, narrative reports |

---

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
