from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sqlite3

import pandas as pd


@dataclass(frozen=True)
class Population:
    """A collection of related population tables at one point in time."""

    households: pd.DataFrame
    persons: pd.DataFrame
    vehicles: pd.DataFrame

    def table(self, name: str) -> pd.DataFrame:
        return {"households": self.households, "persons": self.persons, "vehicles": self.vehicles}[name]

    @classmethod
    def from_dir(cls, path: Path) -> Population:
        return cls(
            households=pd.read_parquet(path / "households.parquet"),
            persons=pd.read_parquet(path / "persons.parquet"),
            vehicles=pd.read_parquet(path / "vehicles.parquet"),
        )

    @classmethod
    def from_sqlite(cls, path: str | Path) -> Population:
        """Load household and person tables from a SQLite database."""
        with sqlite3.connect(path) as connection:
            return cls(
                households=pd.read_sql_query("SELECT * FROM Household", connection),
                persons=pd.read_sql_query("SELECT * FROM Person", connection),
                vehicles=pd.DataFrame(),
            )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Population):
            return NotImplemented
        return all(
            left.equals(right)
            for left, right in zip(
                (self.households, self.persons, self.vehicles),
                (other.households, other.persons, other.vehicles),
                strict=True,
            )
        )
