"""Value types for the compute service.

The service is a tool with a typed contract: it receives rows and an
instruction, and returns a result that carries its own provenance. No model
ever sees a row, and no model ever performs arithmetic.
"""

from dataclasses import dataclass, field
from typing import Any, Literal

Operation = Literal["sum", "mean", "min", "max", "count"]

OPERATIONS: frozenset[str] = frozenset({"sum", "mean", "min", "max", "count"})

# Operations that need the column to actually hold numbers. `count` does not:
# counting non-numeric values is meaningful.
NUMERIC_OPERATIONS: frozenset[str] = frozenset({"sum", "mean", "min", "max"})

# Schema types the catalog uses for numbers. Treated as a HINT only - measured
# on real data, a column declared `double` can still hold 'NA', '0' and null.
NUMERIC_TYPES: frozenset[str] = frozenset({"double", "float", "long", "integer", "int"})


class InvalidAggregationError(ValueError):
    """The requested computation cannot be performed on this dataset."""


@dataclass(frozen=True)
class Aggregation:
    """What to compute.

    column:   the column to aggregate. Required except for `count`, where
              omitting it counts rows.
    group_by: zero or more columns to split by before aggregating.
    """

    op: Operation
    column: str | None = None
    group_by: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ComputeResult:
    """The computed table, plus exactly what it was computed from.

    The counts are not diagnostics, they are part of the answer. A mean over
    23 of 29 states is a different claim from a mean over 29, and the
    faithfulness check cannot tell them apart: both report a number that truly
    appears in the result. Only the denominator distinguishes them, so it
    travels with the number.
    """

    op: Operation
    column: str | None
    group_by: list[str]
    table: list[dict[str, Any]] = field(default_factory=list)
    rows_input: int = 0
    rows_used: int = 0
    rows_excluded: int = 0
    excluded_values: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def is_complete(self) -> bool:
        """True when every input row contributed."""
        return self.rows_excluded == 0

    @property
    def coverage(self) -> str:
        """A phrase an answer can quote verbatim."""
        if self.rows_input == 0:
            return "no rows"
        if self.is_complete:
            return f"all {self.rows_input:,} rows"
        return f"{self.rows_used:,} of {self.rows_input:,} rows"
