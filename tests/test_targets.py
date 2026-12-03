from retail_ltv.snapshot import population, targets
from conftest import CUTOFF


def test_population_excludes_customers_new_after_cutoff(tx):
    assert list(population(tx, CUTOFF)) == [1, 2, 4]


def test_targets(tx):
    t = targets(tx, CUTOFF)
    assert t.loc[1, "active90"] == 1 and t.loc[1, "spend180"] == 50.0
    assert t.loc[2, "active90"] == 0 and t.loc[2, "spend180"] == 99.0
    # a cancellation alone is not a return, and net spend floors at 0
    assert t.loc[4, "active90"] == 0 and t.loc[4, "spend180"] == 0.0
