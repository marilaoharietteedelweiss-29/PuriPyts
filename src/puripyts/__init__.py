"""
PuriPyts - a data cleaning library for our OOP final project.

The short version of what's in here:
  - StringMatcher: our own fuzzy string comparison (Levenshtein + Jaccard),
    reused by NearDuplicateDetector and CategoryNormalizer
  - Structured-data cleaners: NearDuplicateDetector, CategoryNormalizer,
    IQROutlierDetector, ZScoreOutlierDetector, MissingValueImputer,
    DateAmbiguityScanner
  - Unstructured-text cleaners: MojibakeFixer, MarkupStripper
  - CleaningPipeline / CleaningHistory / CleaningReport: chain cleaners
    together, and (new in this version) undo/replay/diff a cleaning run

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
from .missing import MissingValueImputer
from .outliers import IQROutlierDetector, OutlierDetector, ZScoreOutlierDetector
from .pipeline import CleaningPipeline
from .report import CleaningReport

__version__ = "1.0.0"

__all__ = [
    "BaseCleaner",
    "StringMatcher",
    "NearDuplicateDetector",
    "CategoryNormalizer",
    "OutlierDetector",
    "IQROutlierDetector",
    "ZScoreOutlierDetector",
    "MissingValueImputer",
    "DateAmbiguityScanner",
    "MojibakeFixer",
    "MarkupStripper",
    "CleaningPipeline",
    "CleaningHistory",
    "CleaningStep",
    "CleaningReport",
    "__version__",
]
