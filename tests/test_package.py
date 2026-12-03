import pandas as pd
import sqlite3

import popdelta
from popdelta import Population


def test_version():
    assert popdelta.__version__ == "0.1.0"


def test_population_retains_supplied_tables():
    households = pd.DataFrame({"id": [1]})
    persons = pd.DataFrame({"id": [1], "household_id": [1]})
    vehicles = pd.DataFrame({"id": [1], "household_id": [1]})

    population = Population(households, persons, vehicles)

    assert population.households is households
    assert population.persons is persons
    assert population.vehicles is vehicles


def test_population_from_sqlite(tmp_path):
    path = tmp_path / "population.sqlite"
    with sqlite3.connect(path) as connection:
        pd.DataFrame({"id": [1]}).to_sql("Household", connection, index=False)
        pd.DataFrame({"id": [2], "household_id": [1]}).to_sql("Person", connection, index=False)

    population = Population.from_sqlite(path)

    assert population.households.equals(pd.DataFrame({"id": [1]}))
    assert population.persons.equals(pd.DataFrame({"id": [2], "household_id": [1]}))
