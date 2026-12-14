"""
CleaningReport - keeps track of what happened during a pipeline/history run.

Pretty simple class, basically just a list of dicts with a couple of nice
ways to view it (printed summary, or as a DataFrame).
"""

import pandas as pd


class CleaningReport:
    """Holds one entry per cleaning step. Filled in automatically by
    CleaningPipeline / CleaningHistory as they run - you don't normally
    build or call .record() on this yourself.
    """

    def __init__(self):
        self._entries = []

    @property
    def entries(self):
        """Copy of the recorded steps (list of dicts)."""
        return [dict(e) for e in self._entries]

    def record(self, name, before, after, changes=0, details=""):
        """Add one step's results to the report."""
        self._entries.append({
            "step": len(self._entries) + 1,
            "cleaner": name,
            "rows_before": int(before),
            "rows_after": int(after),
            "changes": int(changes),
            "details": details,
        })

    def clear(self):
        """Wipe every recorded step - called at the start of a new run."""
        self._entries.clear()

    def summary(self):
        """Same info as above, but as a DataFrame so it's easier to inspect/export."""
        columns = ["step", "cleaner", "rows_before", "rows_after", "changes", "details"]
        return pd.DataFrame(self._entries, columns=columns)

    def __len__(self):
        """Number of steps recorded."""
        return len(self._entries)

    def __str__(self):
        """A readable, printable version of the report."""
        if not self._entries:
            return "Cleaning Report: no steps recorded yet."
        line = "-" * 60
        rows = ["Cleaning Report", line]
        for e in self._entries:
            rows.append(f"{e['step']}. {e['cleaner']:<22}{e['details']}")
        rows.append(line)
        rows.append(f"Rows: {self._entries[0]['rows_before']} -> {self._entries[-1]['rows_after']}")
        return "\n".join(rows)

    def __repr__(self):
        """Short form, e.g. CleaningReport(steps=3)."""
        return f"CleaningReport(steps={len(self._entries)})"
