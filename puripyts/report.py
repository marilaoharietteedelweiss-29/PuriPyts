"""Summary of what a cleaning pipeline changed."""

import pandas as pd


class CleaningReport:
    """Record what each cleaning step did.

    A :class:`CleaningPipeline` fills this report as it runs, one entry per
    cleaner. Print the report to see a readable summary, or call
    :meth:`summary` to get the same information as a DataFrame.

    Example:
        >>> print(pipeline.report)
    """

    def __init__(self):
        """Create an empty report."""
        self._entries = []

    @property
    def entries(self):
        """list[dict]: A copy of the recorded steps."""
        return [dict(e) for e in self._entries]

    def record(self, name, before, after, changes=0, details=""):
        """Add one cleaning step to the report.

        Args:
            name (str): The cleaner's name.
            before (int): Number of rows before the step.
            after (int): Number of rows after the step.
            changes (int): Rows or values changed by the step.
            details (str): A short description of what happened.
        """
        self._entries.append({
            "step": len(self._entries) + 1,
            "cleaner": name,
            "rows_before": int(before),
            "rows_after": int(after),
            "changes": int(changes),
            "details": details,
        })

    def clear(self):
        """Remove all recorded steps."""
        self._entries.clear()

    def summary(self):
        """Return the report as a table.

        Returns:
            pandas.DataFrame: One row per cleaning step.
        """
        columns = ["step", "cleaner", "rows_before", "rows_after", "changes", "details"]
        return pd.DataFrame(self._entries, columns=columns)

    def __len__(self):
        """Return the number of recorded steps."""
        return len(self._entries)

    def __str__(self):
        """Return a readable summary of every step."""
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
        """Return a short representation, e.g. ``CleaningReport(steps=3)``."""
        return f"CleaningReport(steps={len(self._entries)})"
