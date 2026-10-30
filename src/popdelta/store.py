from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pandas as pd

from popdelta.population import Population

_TABLE_NAMES = ("households", "persons", "vehicles")
_DELTA_NAME = re.compile(r"^(\d+)_([^/]+)$")


@dataclass(frozen=True)
class PopulationStore:
    """On-disk population state and its ordered, visible deltas."""

    path: Path

    @property
    def current_state_path(self) -> Path:
        return self.path / "current_state"

    @property
    def deltas_path(self) -> Path:
        return self.path / "deltas"

    @classmethod
    def create(cls, path: Path, population: Population) -> PopulationStore:
        store = cls(path)
        if store.path.exists():
            raise FileExistsError(f"Population store already exists: {store.path}")
        store.current_state_path.mkdir(parents=True)
        store.deltas_path.mkdir()
        initial_delta_path = store.deltas_path / "1_initial_commit"
        initial_delta_path.mkdir()
        (initial_delta_path / "manifest.json").write_text(
            json.dumps(
                {
                    "name": "Initial commit",
                    "tables": {name: [] for name in _TABLE_NAMES},
                },
                indent=2,
            )
            + "\n"
        )
        store._write_population(population)
        for name in _TABLE_NAMES:
            getattr(population, name).to_parquet(initial_delta_path / f"{name}.parquet", index=False)
        return store

    @classmethod
    def open(cls, path: Path) -> PopulationStore:
        store = cls(path)
        if not store.current_state_path.is_dir() or not store.deltas_path.is_dir():
            raise ValueError(f"Not a population store: {path}")
        return store

    def read(self) -> Population:
        tables = {
            name: pd.read_parquet(self.current_state_path / f"{name}.parquet")
            for name in _TABLE_NAMES
        }
        return Population(**tables)

    def current_state(self) -> Population:
        return self.read()

    def replay_commits(self, upto: str | None = None) -> Population:
        names = self.delta_names()
        if upto is not None:
            if upto not in names:
                raise ValueError(f"Unknown delta: {upto}")
            names = names[: names.index(upto) + 1]
        population = Population.from_dir(self.deltas_path / names[0])
        for name in names[1:]:
            population = self._apply_delta_to_population(population, name)
        return population

    def _apply_delta_to_population(self, population: Population, name: str) -> Population:
        delta_path = self.deltas_path / name
        manifest = json.loads((delta_path / "manifest.json").read_text())
        tables = {table: getattr(population, table).copy() for table in _TABLE_NAMES}
        for table, operations in manifest["tables"].items():
            tables[table] = self._apply_operations(tables[table], operations, delta_path)
        return Population(**tables)

    def apply_delta(self, name: str) -> None:
        delta_path = self.deltas_path / name
        manifest_path = delta_path / "manifest.json"
        manifest = cast(dict[str, Any], json.loads(manifest_path.read_text()))
        population = self.read()
        tables = {name: getattr(population, name).copy() for name in _TABLE_NAMES}

        for table_name, operations in manifest["tables"].items():
            if table_name not in tables:
                raise ValueError(f"Unknown population table: {table_name}")
            tables[table_name] = self._apply_operations(tables[table_name], operations, delta_path)

        self._write_population(Population(**tables))

    def delta_names(self) -> list[str]:
        deltas = []
        for path in self.deltas_path.iterdir():
            if not path.is_dir():
                continue
            match = _DELTA_NAME.fullmatch(path.name)
            if match is None:
                raise ValueError(f"Delta directory must be named '<number>_<name>': {path.name}")
            deltas.append((int(match.group(1)), path.name))
        numbers = [number for number, _ in deltas]
        if len(numbers) != len(set(numbers)):
            raise ValueError("Delta directory IDs must be unique")
        return [name for _, name in sorted(deltas)]

    def create_delta(self, name: str) -> Path:
        numbers = [self._delta_id(delta) for delta in self.delta_names()]
        next_id = max(numbers, default=0) + 1
        delta_path = self.deltas_path / f"{next_id}_{name}"
        delta_path.mkdir()
        return delta_path

    def add_to_current_delta(
        self,
        table: str,
        rows: dict[str, pd.DataFrame] | None = None,
        columns: dict[str, Any] | None = None,
    ) -> None:
        if rows and columns:
            raise ValueError("Rows and column operations must be added to the delta separately")
        if table not in _TABLE_NAMES:
            raise ValueError(f"Unknown population table: {table}")
        delta_names = self.delta_names()
        if not delta_names:
            raise ValueError("No current delta exists")
        delta_path = self.deltas_path / delta_names[-1]
        manifest_path = delta_path / "manifest.json"
        if manifest_path.exists():
            manifest = cast(dict[str, Any], json.loads(manifest_path.read_text()))
        else:
            manifest = {"name": delta_names[-1], "tables": {}}
        tables = cast(dict[str, list[dict[str, Any]]], manifest.setdefault("tables", {}))
        operations = tables.setdefault(table, [])
        self._add_row_operations(table, delta_path, operations, rows or {})
        self._add_column_operations(table, delta_path, operations, columns or {})
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    @staticmethod
    def _add_row_operations(
        table: str, delta_path: Path, operations: list[dict[str, Any]], rows: dict[str, pd.DataFrame]
    ) -> None:
        for action, frame in rows.items():
            if action not in {"add", "delete"}:
                raise ValueError(f"Unsupported row action: {action}")
            if not isinstance(frame, pd.DataFrame):
                raise TypeError("Delta rows must be pandas DataFrames")
            operation = "add_rows" if action == "add" else "delete_rows"
            file_name = f"{table}/{action}_rows_{len(operations)}.parquet"
            (delta_path / table).mkdir(parents=True, exist_ok=True)
            frame.to_parquet(delta_path / file_name, index=False)
            operations.append({operation: file_name})

    @staticmethod
    def _add_column_operations(
        table: str, delta_path: Path, operations: list[dict[str, Any]], columns: dict[str, Any]
    ) -> None:
        for action, values in columns.items():
            if action == "delete":
                if not isinstance(values, list):
                    raise TypeError("Deleted columns must be a list")
                operations.append({"delete_columns": values})
                continue
            if action == "replace":
                if not isinstance(values, pd.Series):
                    raise TypeError("Replacement column must be a pandas Series")
                column, frame = values.name, values.to_frame()
                operation_value = {column: f"{table}/replace_{column}_{len(operations)}.parquet"}
                operation = "replace_columns"
                file_name = operation_value[column]
            elif action == "add":
                if not isinstance(values, pd.DataFrame) or len(values.columns) != 1:
                    raise TypeError("Added columns must be a one-column pandas DataFrame")
                column, frame = values.columns[0], values
                operation, file_name = "add_columns", f"{table}/add_{column}_{len(operations)}.parquet"
                operation_value = file_name
            else:
                raise ValueError(f"Unsupported column action: {action}")
            (delta_path / table).mkdir(parents=True, exist_ok=True)
            frame.to_parquet(delta_path / file_name, index=False)
            operations.append({operation: operation_value})

    def commit_current_delta(self) -> Population:
        delta_names = self.delta_names()
        if not delta_names:
            raise ValueError("No current delta exists")
        self.apply_delta(delta_names[-1])
        return self.read()

    def apply_deltas(self) -> None:
        for name in self.delta_names():
            self.apply_delta(name)

    @staticmethod
    def _apply_operations(frame: pd.DataFrame, operations: list[dict[str, Any]], delta_path: Path) -> pd.DataFrame:
        for operation in operations:
            if len(operation) != 1:
                raise ValueError(f"Each operation must contain exactly one action: {operation}")
            action, value = next(iter(operation.items()))
            if action == "add_rows":
                frame = PopulationStore._add_rows(frame, delta_path / value)
            elif action == "delete_rows":
                frame = PopulationStore._delete_rows(frame, delta_path / value)
            elif action == "replace_columns":
                frame = PopulationStore._replace_columns(frame, value, delta_path)
            elif action == "add_columns":
                additions = pd.read_parquet(delta_path / value)
                if len(additions) != len(frame) or len(additions.columns) != 1:
                    raise ValueError("Added column must contain exactly one value for each current row")
                frame[additions.columns[0]] = additions.iloc[:, 0].to_numpy()
            elif action == "delete_columns":
                frame = frame.drop(columns=value)
            else:
                raise ValueError(f"Unsupported delta action: {action}")

        return frame

    @staticmethod
    def _add_rows(frame: pd.DataFrame, path: Path) -> pd.DataFrame:
        return pd.concat([frame, pd.read_parquet(path)], ignore_index=True)

    @staticmethod
    def _delete_rows(frame: pd.DataFrame, path: Path) -> pd.DataFrame:
        deleted_rows = pd.read_parquet(path)
        if not set(deleted_rows.columns).issubset(frame.columns):
            raise ValueError("Deleted rows must contain columns from the table")
        merged = frame.merge(deleted_rows.drop_duplicates(), on=list(deleted_rows.columns), how="left", indicator=True)
        return merged.loc[merged["_merge"] == "left_only", frame.columns].reset_index(drop=True)

    @staticmethod
    def _replace_columns(frame: pd.DataFrame, replacements: dict[str, str], delta_path: Path) -> pd.DataFrame:
        for column, file_name in replacements.items():
            replacement = pd.read_parquet(delta_path / file_name)
            if list(replacement.columns) != [column]:
                raise ValueError(f"Replacement file for {column!r} must contain only that column")
            if len(replacement) != len(frame):
                raise ValueError(f"Replacement column {column!r} has {len(replacement)} values; expected {len(frame)}")
            frame[column] = replacement[column].to_numpy()
        return frame

    def _write_population(self, population: Population) -> None:
        for name in _TABLE_NAMES:
            getattr(population, name).to_parquet(self.current_state_path / f"{name}.parquet", index=False)

    @staticmethod
    def _delta_id(name: str) -> int:
        match = _DELTA_NAME.fullmatch(name)
        if match is None:
            raise ValueError(f"Delta directory must be named '<number>_<name>': {name}")
        return int(match.group(1))
