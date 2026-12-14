# ABOUTME: Tests for the benchmark data anonymizer, including already selected files.
# ABOUTME: Checks mappings, written output files, and that the CLI can run on the output.

import csv
from pathlib import Path

import tomli_w
from click.testing import CliRunner

from benchmarks.anonymize_data import (
    anonymize_files,
    anonymize_people,
    create_address_mappings,
    create_feature_mappings,
    create_id_mapping,
)
from sortition_algorithms.__main__ import cli

FEATURES_CSV = """feature,value,min,max
Gender,Male,1,3
Gender,Female,1,3
Age,Young,1,3
Age,Old,1,3
"""

# Two people share an address (in different case), and each feature value has
# plenty of people so a selection of 4 is feasible after address exclusion.
PEOPLE_CSV = """person_id,name,email,Gender,Age,street,postcode
p1,Alice,a@example.org,Female,Young,1 High St,AB1 2CD
p2,Bob,b@example.org,Male,Old,1 high st,ab1 2cd
p3,Carol,c@example.org,Female,Old,2 Low Rd,EF3 4GH
p4,Dan,d@example.org,Male,Young,3 Mid Ln,IJ5 6KL
p5,Erin,e@example.org,Female,Young,4 Top Ave,MN7 8OP
p6,Frank,f@example.org,Male,Old,5 End Way,QR9 0ST
p7,Gina,g@example.org,Female,Old,6 Side St,UV1 2WX
p8,Hugo,h@example.org,Male,Young,7 Back Rd,YZ3 4AB
p9,Iris,i@example.org,Female,Young,8 Bend Cl,CD5 6EF
p10,Jack,j@example.org,Male,Old,9 Hill Dr,GH7 8IJ
"""

# Already selected files only need ID and address columns. One person here
# shares an address with p3 in the people file, and one is also in the people file.
ALREADY_SELECTED_CSV = """person_id,name,street,postcode
s1,Zed, 2 LOW RD ,EF3 4GH
p10,Jack,9 Hill Dr,GH7 8IJ
s2,Yan,99 Far Away,ZZ9 9ZZ
"""

SETTINGS = {
    "id_column": "person_id",
    "check_same_address": True,
    "check_same_address_columns": ["street", "postcode"],
    "columns_to_keep": ["name", "email"],
    "selection_algorithm": "maximin",
}


def write_inputs(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    people_path = tmp_path / "people_in.csv"
    people_path.write_text(PEOPLE_CSV)
    already_selected_path = tmp_path / "already_selected_in.csv"
    already_selected_path.write_text(ALREADY_SELECTED_CSV)
    features_path = tmp_path / "features_in.csv"
    features_path.write_text(FEATURES_CSV)
    settings_path = tmp_path / "settings_in.toml"
    with open(settings_path, "wb") as f:
        tomli_w.dump(SETTINGS, f)
    return people_path, already_selected_path, features_path, settings_path


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def rows_from(csv_text: str) -> list[dict[str, str]]:
    return list(csv.DictReader(csv_text.splitlines()))


class TestCreateIdMapping:
    def test_ids_numbered_in_order_of_first_appearance(self):
        rows = [{"pid": "x"}, {"pid": "y"}, {"pid": "z"}]
        assert create_id_mapping(rows, "pid") == {"x": "1", "y": "2", "z": "3"}

    def test_repeated_id_across_files_gets_same_value(self):
        rows = rows_from(PEOPLE_CSV) + rows_from(ALREADY_SELECTED_CSV)
        id_map = create_id_mapping(rows, "person_id")
        assert id_map["p10"] == "10"
        assert id_map["s1"] == "11"
        assert id_map["s2"] == "12"
        assert len(id_map) == 12


class TestCreateAddressMappings:
    def test_addresses_match_ignoring_case_and_whitespace(self):
        rows = rows_from(PEOPLE_CSV) + rows_from(ALREADY_SELECTED_CSV)
        _, value_maps = create_address_mappings(rows, ["street", "postcode"])
        # "1 High St" and "1 high st" are one address
        assert value_maps["street"]["1 high st"] == "a1value1"
        # " 2 LOW RD " in the already selected file matches "2 Low Rd" in people
        assert value_maps["street"]["2 low rd"] == "a1value2"
        assert len(value_maps["street"]) == 10
        assert len(value_maps["postcode"]) == 10


class TestAnonymizePeople:
    def test_missing_feature_columns_are_blank(self):
        people_rows = rows_from(PEOPLE_CSV)
        already_selected_rows = rows_from(ALREADY_SELECTED_CSV)
        all_rows = people_rows + already_selected_rows
        feature_info = {"Gender": ["Male", "Female"], "Age": ["Young", "Old"]}
        feature_name_map, feature_value_maps = create_feature_mappings(feature_info)
        address_columns = ["street", "postcode"]
        address_col_map, address_value_maps = create_address_mappings(all_rows, address_columns)

        header, new_rows = anonymize_people(
            already_selected_rows,
            "person_id",
            create_id_mapping(all_rows, "person_id"),
            feature_info,
            feature_name_map,
            feature_value_maps,
            address_columns,
            address_col_map,
            address_value_maps,
        )

        assert header == ["id", "feature1", "feature2", "address1", "address2"]
        assert new_rows[0] == {
            "id": "11",
            "feature1": "",
            "feature2": "",
            "address1": "a1value2",
            "address2": "a2value2",
        }

    def test_unknown_feature_value_reports_the_value(self, capsys):
        rows = [{"pid": "x", "Gender": "Other"}]
        feature_info = {"Gender": ["Male", "Female"]}
        feature_name_map, feature_value_maps = create_feature_mappings(feature_info)

        _, new_rows = anonymize_people(
            rows,
            "pid",
            create_id_mapping(rows, "pid"),
            feature_info,
            feature_name_map,
            feature_value_maps,
            [],
            {},
            {},
        )

        assert new_rows[0]["feature1"] == "f1unknown"
        output = capsys.readouterr().out
        assert "unknown! Row: 1 Feature: Gender, value: Other, possible values: Male, Female" in output


class TestAnonymizeFiles:
    def test_already_selected_written_with_compatible_columns(self, tmp_path, capsys):
        people_path, already_selected_path, features_path, settings_path = write_inputs(tmp_path)
        output_dir = tmp_path / "out"

        anonymize_files(people_path, features_path, settings_path, output_dir, already_selected_path)

        people_header, people_rows = read_csv(output_dir / "people.csv")
        selected_header, selected_rows = read_csv(output_dir / "already_selected.csv")
        assert selected_header == people_header == ["id", "feature1", "feature2", "address1", "address2"]

        people_by_id = {row["id"]: row for row in people_rows}
        # s1 shares p3's address
        assert selected_rows[0]["address1"] == people_by_id["3"]["address1"]
        assert selected_rows[0]["address2"] == people_by_id["3"]["address2"]
        # p10 keeps the same ID and address in both files
        assert selected_rows[1]["id"] == "10"
        assert selected_rows[1]["address1"] == people_by_id["10"]["address1"]
        # p1 and p2 share an address despite different case
        assert people_by_id["1"]["address1"] == people_by_id["2"]["address1"]

        # nothing identifying survives
        for path in output_dir.iterdir():
            content = path.read_text()
            for sensitive in ("Alice", "Zed", "example.org", "High St", "person_id", "Gender"):
                assert sensitive not in content

        output = capsys.readouterr().out
        assert "Wrote 3 already selected people" in output

    def test_no_already_selected_file_written_when_not_given(self, tmp_path, capsys):
        people_path, _, features_path, settings_path = write_inputs(tmp_path)
        output_dir = tmp_path / "out"

        anonymize_files(people_path, features_path, settings_path, output_dir)

        assert sorted(p.name for p in output_dir.iterdir()) == ["features.csv", "people.csv", "settings.toml"]
        _, people_rows = read_csv(output_dir / "people.csv")
        assert [row["id"] for row in people_rows] == [str(i) for i in range(1, 11)]
        assert "already selected" not in capsys.readouterr().out


def test_cli_runs_with_anonymized_already_selected(tmp_path, capsys):
    people_path, already_selected_path, features_path, settings_path = write_inputs(tmp_path)
    output_dir = tmp_path / "out"
    anonymize_files(people_path, features_path, settings_path, output_dir, already_selected_path)
    capsys.readouterr()

    selected_path = tmp_path / "selected.csv"
    remaining_path = tmp_path / "remaining.csv"
    result = CliRunner().invoke(
        cli,
        [
            "csv",
            f"--settings={output_dir / 'settings.toml'}",
            f"--features-csv={output_dir / 'features.csv'}",
            f"--people-csv={output_dir / 'people.csv'}",
            f"--already-selected-csv={output_dir / 'already_selected.csv'}",
            f"--selected-csv={selected_path}",
            f"--remaining-csv={remaining_path}",
            "--number-wanted=4",
            "--no-progress",
        ],
    )

    assert result.exit_code == 0, result.output
    # p3 (id 3) shares an address with an already selected person, and p10
    # (id 10) is already selected, so both must be excluded from selection.
    assert "Dropped 2 people who have an address matching a selected person" in result.output
    _, selected_rows = read_csv(selected_path)
    selected_ids = {row["id"] for row in selected_rows}
    assert len(selected_ids) == 4
    assert not selected_ids & {"3", "10"}
