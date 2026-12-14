"""
PuriPyts - a data cleaning library for our OOP final project.

We trimmed this down to the features we can actually defend as original
(cut a couple of things, like missing-value filling, that were really
just our own dropna/fillna with extra steps). What's left:
  - StringMatcher: our own fuzzy string comparison (Levenshtein + Jaccard),
    reused by NearDuplicateDetector and CategoryNormalizer
  - Structured-data cleaners: NearDuplicateDetector, CategoryNormalizer,
    DateAmbiguityScanner
  - Unstructured-text cleaners: MojibakeFixer, MarkupStripper
  - CleaningHistory / CleaningReport: run cleaners in sequence, with
    undo/replay/diff on top - our headline feature

See the README for the actual OOP breakdown (inheritance, composition,
etc) - didn't want to repeat all of that in a module docstring too.
"""

from .base import BaseCleaner
from .categories import CategoryNormalizer
from .dates import DateAmbiguityScanner
from .duplicates import NearDuplicateDetector
from .encoding import MojibakeFixer
from .history import CleaningHistory, CleaningStep
from .markup import MarkupStripper
from .matching import StringMatcher
from .report import CleaningReport

__version__ = "1.0.0"

__all__ = [
    "BaseCleaner",
    "StringMatcher",
    "NearDuplicateDetector",
    "CategoryNormalizer",
    "DateAmbiguityScanner",
    "MojibakeFixer",
    "MarkupStripper",
    "CleaningHistory",
    "CleaningStep",
    "CleaningReport",
    "__version__",
]
