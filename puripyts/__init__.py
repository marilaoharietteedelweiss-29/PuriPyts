"""PuriPyts: A Python library that purifies messy data.

Reusable, object-oriented cleaners for pandas DataFrames that can be run
on their own or chained together in a :class:`CleaningPipeline`. A
:class:`CleaningHistory` goes further: it remembers every step so a run can
be undone, replayed on a new dataset, or compared against another run.
"""

from .base import BaseCleaner
from .duplicates import DuplicateRemover
from .history import CleaningHistory, CleaningStep
from .missing import MissingValueHandler
from .outliers import OutlierHandler
from .pipeline import CleaningPipeline
from .report import CleaningReport
from .text import TextNormalizer

__version__ = "0.2.0"

__all__ = [
    "BaseCleaner",
    "MissingValueHandler",
    "DuplicateRemover",
    "OutlierHandler",
    "TextNormalizer",
    "CleaningPipeline",
    "CleaningHistory",
    "CleaningStep",
    "CleaningReport",
    "__version__",
]
