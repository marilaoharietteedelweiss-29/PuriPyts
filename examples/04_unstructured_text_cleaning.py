"""Demo 4: the unstructured-text cleaners (MojibakeFixer, MarkupStripper).

Run from the project root:  python examples/04_unstructured_text_cleaning.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pandas as pd

from puripyts import MarkupStripper, MojibakeFixer
from puripyts.encoding import fix_mojibake
from puripyts.markup import strip_markup

HTML_FILE = os.path.join(os.path.dirname(__file__), "..", "data", "sample_html.txt")


def main():
    """Clean one raw HTML blob two different ways, then show it working on a DataFrame column."""
    with open(HTML_FILE, encoding="utf-8") as f:
        raw = f.read()

    print("--- Raw text ---")
    print(raw)

    print("\n--- After fix_mojibake() (plain string, not even in a DataFrame) ---")
    fixed_encoding = fix_mojibake(raw)
    print(fixed_encoding)

    print("\n--- After strip_markup() on top of that ---")
    plain_text = strip_markup(fixed_encoding)
    print(plain_text)

    print("\n--- Same thing, but as cleaner classes on a DataFrame column ---")
    df = pd.DataFrame({"review": [raw, "cafÃ© was lovely, <b>would</b> go again"]})
    cleaned = MojibakeFixer().clean(df)
    cleaned = MarkupStripper().clean(cleaned)
    for i, text in enumerate(cleaned["review"]):
        print(f"[{i}] {text}")


if __name__ == "__main__":
    main()
