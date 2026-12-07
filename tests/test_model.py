from retail_ltv.model import usable_cutoffs


def test_only_fully_known_snapshots_are_used():
    assert usable_cutoffs("2010-12-01") == ["2010-06-01", "2010-09-01"]
    assert usable_cutoffs("2010-09-01") == ["2010-06-01"]
    # the 180-day spend target needs longer: September's window runs into the test period
    assert usable_cutoffs("2010-12-01", horizon_days=180) == ["2010-06-01"]
