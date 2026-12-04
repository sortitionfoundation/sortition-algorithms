import pytest

from sortition_algorithms.core import multi_selection_to_table, run_stratification, selected_remaining_tables
from tests.helpers import create_gender_only_features, create_simple_people, create_test_scenario, create_test_settings
from tests.synthetic_data import medium_dataset


@pytest.mark.slow
def test_run_stratification_basic_success():
    """Test basic successful run of stratification algorithm."""
    # Create test scenario with coordinated objects
    features, people, settings = create_test_scenario(
        people_count=6,
        max_attempts=10,
        selection_algorithm="maximin",
    )

    # Run stratification
    success, committees, report = run_stratification(
        features=features,
        people=people,
        number_people_wanted=4,
        settings=settings,
        test_selection=True,  # Use deterministic selection for testing
        number_selections=1,
    )

    # Check results
    assert success is True
    assert len(committees) == 1
    assert len(committees[0]) == 4
    assert isinstance(committees[0], frozenset)
    assert "SUCCESS" in report.as_text()


def test_run_stratification_infeasible_quotas():
    """Test run_stratification with infeasible quotas."""
    # Create features where it's impossible to select the desired number
    features = create_gender_only_features(min_val=1, max_val=1)
    settings = create_test_settings(columns_to_keep=["name"])
    people = create_simple_people(features, settings, count=2)

    # Should raise exception for invalid desired number (can't select 4 from 2 total)
    success, _, report = run_stratification(
        features=features,
        people=people,
        number_people_wanted=4,  # Impossible: need 1 male + 1 female = 2 max
        settings=settings,
    )

    assert not success
    assert "out of the range" in str(report.last_error())


@pytest.mark.slow
def test_run_stratification_maximin_single_attempt():
    """ILP-based algorithms run once and do not retry.

    Only the legacy algorithm retries; this test exercises a maximin run and
    asserts that no trial-number messages appear in the report (trial numbers
    are now emitted only by legacy's retry wrapper).
    """
    features, people, settings = create_test_scenario(
        people_count=6,
        max_attempts=3,
        selection_algorithm="maximin",
    )

    success, committees, report = run_stratification(
        features=features,
        people=people,
        number_people_wanted=4,
        settings=settings,
    )

    assert success is True
    assert len(committees) == 1
    assert len(committees[0]) == 4

    # No trial-number messages should appear for non-legacy algorithms.
    assert "Trial number" not in report.as_text()


@pytest.mark.slow
def test_run_stratification_legacy_emits_trial_messages():
    """Legacy runs inside run_stratification should emit trial-number messages."""
    features, people, settings = create_test_scenario(
        people_count=8,
        max_attempts=10,
        selection_algorithm="legacy",
    )

    success, committees, report = run_stratification(
        features=features,
        people=people,
        number_people_wanted=4,
        settings=settings,
    )

    assert success is True
    assert len(committees) == 1
    assert len(committees[0]) == 4

    # Legacy's retry wrapper emits at least one trial-number message.
    assert "Trial number" in report.as_text()


def test_selected_table_rows_are_in_sorted_id_order():
    """The selected people come out in id order, not in the arbitrary order of the frozenset passed in."""
    dataset = medium_dataset()
    selected = frozenset(list(dataset.people)[::2])
    assert len(selected) >= 20

    selected_rows, _, _ = selected_remaining_tables(dataset.people, selected, dataset.features, dataset.settings())

    selected_ids = [row[0] for row in selected_rows[1:]]
    assert selected_ids == sorted(selected)


def test_multi_selection_table_rows_are_in_sorted_id_order():
    """Each assembly's ids come out in id order, not in the arbitrary order of its frozenset."""
    people_ids = list(medium_dataset().people)
    selections = [frozenset(people_ids[::2]), frozenset(people_ids[1::2])]

    table = multi_selection_to_table(selections)

    assert table[0] == ["Assembly 0", "Assembly 1"]
    assert table[1:] == [sorted(selections[0]), sorted(selections[1])]
