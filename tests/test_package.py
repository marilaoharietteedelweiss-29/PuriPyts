"""Tests that check the package as a whole, not any one class."""

import inspect

import puripyts


def test_version_string():
    assert isinstance(puripyts.__version__, str)
    assert puripyts.__version__.count(".") == 2


def test_all_exports_exist():
    for name in puripyts.__all__:
        assert hasattr(puripyts, name), name


def test_expected_classes_are_exported():
    classes = [n for n in puripyts.__all__ if n[0].isupper()]
    assert sorted(classes) == sorted([
        "BaseCleaner", "StringMatcher",
        "NearDuplicateDetector", "CategoryNormalizer",
        "OutlierDetector", "IQROutlierDetector", "ZScoreOutlierDetector",
        "MissingValueImputer", "DateAmbiguityScanner",
        "MojibakeFixer", "MarkupStripper",
        "CleaningPipeline", "CleaningHistory", "CleaningStep", "CleaningReport",
    ])


def _is_exempt(attr):
    """Private helpers and __init__ don't need a docstring, everything else does."""
    if attr == "__init__":
        return True
    is_dunder = attr.startswith("__") and attr.endswith("__")
    if is_dunder:
        return False  # dunders are part of the public behavior, still need one
    return attr.startswith("_")


def test_every_public_method_has_a_docstring():
    for name in puripyts.__all__:
        obj = getattr(puripyts, name)
        if not inspect.isclass(obj):
            continue
        assert obj.__doc__, f"{name} has no class docstring"
        for attr, member in inspect.getmembers(obj, inspect.isfunction):
            if not member.__qualname__.startswith(obj.__name__):
                continue
            if _is_exempt(attr):
                continue
            assert member.__doc__, f"{name}.{attr} has no docstring"
