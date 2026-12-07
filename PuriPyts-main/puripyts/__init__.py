"""PuriPyts: A Python library that purifies messy data.

Reusable, object-oriented cleaners for pandas DataFrames that can be run
on their own or chained together in a :class:`CleaningPipeline`.
"""

from .base import BaseCleaner
from .duplicates import DuplicateRemover
from .missing import MissingValueHandler
from .outliers import OutlierHandler
from .pipeline import CleaningPipeline
from .report import CleaningReport
from .text import TextNormalizer

__version__ = "0.1.0"

__all__ = [
    "BaseCleaner",
    "MissingValueHandler",
    "DuplicateRemover",
    "OutlierHandler",
    "TextNormalizer",
    "CleaningPipeline",
    "CleaningReport",
    "__version__",
]
