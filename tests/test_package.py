"""Tests for the package as a whole."""

import puripyts


def test_version_string():
    assert isinstance(puripyts.__version__, str)
    assert puripyts.__version__.count(".") == 2


def test_all_exports_exist():
    for name in puripyts.__all__:
        assert hasattr(puripyts, name), name


def test_nine_classes_exported():
    classes = [n for n in puripyts.__all__ if n[0].isupper()]
    assert sorted(classes) == sorted([
        "BaseCleaner", "MissingValueHandler", "DuplicateRemover",
        "OutlierHandler", "TextNormalizer", "CleaningPipeline", "CleaningReport",
        "CleaningHistory", "CleaningStep",
    ])


def test_every_public_method_has_a_docstring():
    import inspect
    for name in puripyts.__all__:
        obj = getattr(puripyts, name)
        if not inspect.isclass(obj):
            continue
        assert obj.__doc__, f"{name} has no class docstring"
        for attr, member in inspect.getmembers(obj, inspect.isfunction):
            if member.__qualname__.startswith(obj.__name__):
                assert member.__doc__, f"{name}.{attr} has no docstring"
