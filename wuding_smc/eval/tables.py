"""Results tables with mandatory header, footer and status label (results/README.md)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

__all__ = ["ResultsTable", "ALLOWED_STATUS", "render_table"]

ALLOWED_STATUS = {"draft", "internal", "gate-passed", "negative-result"}


@dataclass
class ResultsTable:
    title: str
    columns: Sequence[str]
    rows: Sequence[Sequence[Any]]
    header: str
    footer: Sequence[str] = field(default_factory=list)
    status: str = "internal"
    notes: Sequence[str] = field(default_factory=list)

    def validate(self) -> None:
        if self.status not in ALLOWED_STATUS:
            raise ValueError(f"status must be one of {sorted(ALLOWED_STATUS)}, got {self.status!r}")
        if not self.header or "configs:" not in self.header:
            if self.status != "draft":
                raise ValueError("a non-draft table must carry the config revision header")
        if len(self.columns) != len(self.rows[0]) if self.rows else False:
            raise ValueError("column / row width mismatch")

    def to_markdown(self) -> str:
        self.validate()
        lines = [f"### {self.title}", "", f"`status: {self.status}`", "", "```", self.header, "```", ""]
        head = "| " + " | ".join(str(c) for c in self.columns) + " |"
        sep = "|" + "|".join("---" for _ in self.columns) + "|"
        lines += [head, sep]
        for row in self.rows:
            lines.append("| " + " | ".join(_fmt(c) for c in row) + " |")
        if self.notes:
            lines += ["", *[f"- {n}" for n in self.notes]]
        if self.footer:
            lines += ["", "<sub>", *[f"{f}<br>" for f in self.footer], "</sub>"]
        return "\n".join(lines)


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def render_table(table: ResultsTable) -> str:
    return table.to_markdown()