"""Tests for RunRecordClass.py: the folder that keeps a run, and repeating a run from it."""
import hashlib
import json
import re
import shutil
import subprocess
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List

import pandas as pd
import pytest

import osem
import osem.main
import osem.RunRecordClass
from osem.MainLoop import AssetsExhaustedError
from osem.ReportClass import describe_run
from osem.RunRecordClass import CodeVersion, RunRecord, get_code_version, record_run

FIXTURE = Path(__file__).resolve().parent / "fixed_settings"
FIXTURE_INPUT = Path("unit_tests", "fixed_settings", "Input")  # As the fixture ALM.ini names it
COMMIT = "b466939b86c82b197276f2565edf675a398bd1f2"
COMMITTED = CodeVersion("0.1.0", "ab" * 32, COMMIT, False)


@pytest.fixture
def working_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # Three years are enough here. The code counts as committed, whatever the state of this repository is
    folder = tmp_path / "work"
    shutil.copytree(FIXTURE / "Input", folder / FIXTURE_INPUT)
    shutil.copy(FIXTURE / "ALM.ini", folder / "ALM.ini")
    _set_parameters(folder, n_proj_years="3")
    monkeypatch.chdir(folder)
    monkeypatch.setattr(osem.RunRecordClass, "get_code_version", lambda: COMMITTED)
    return folder


def _set_parameters(folder: Path, **values: str) -> None:
    parameters = folder / FIXTURE_INPUT / "Parameters.csv"
    text = parameters.read_text(encoding="utf-8-sig")
    for name, value in values.items():
        text = re.sub(rf"(?m)^{name},[^\r\n]*", f"{name},{value}", text)
    parameters.write_text(text, encoding="utf-8")


def _runs(folder: Path) -> List[Path]:
    return sorted((folder / "Output" / "Runs").iterdir(), key=lambda path: path.stat().st_ctime_ns)


def _run_info(run: Path) -> Any:
    return json.loads((run / "run_info.json").read_text(encoding="utf-8"))


# ---------- the folder of a run ----------

def test_main_keeps_the_run_with_its_inputs(working_folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(osem.RunRecordClass.getpass, "getuser", lambda: "ana")
    _set_parameters(working_folder, liability_mode="unit_linked")

    osem.main.main()

    [run] = _runs(working_folder)
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}_\d{6}", run.name)
    assert sorted(path.name for path in run.iterdir()) == ["ALM.ini", "Output", "run.log", "run_info.json", "unit_tests"]
    info = _run_info(run)
    assert (info["run"], info["status"], info["user"]) == (run.name, "completed", "ana")
    assert (info["osem_version"], info["commit"], info["uncommitted_changes"]) == ("0.1.0", COMMIT, False)
    assert info["packages"]["pandas"] == pd.__version__
    assert info["started"] <= info["finished"]
    assert info["inputs_changed_during_run"] == []
    for entry in info["inputs"]:
        copy = run / entry["copy"]
        assert copy.read_bytes() == Path(entry["file"]).read_bytes()
        assert entry["sha256"] == hashlib.sha256(copy.read_bytes()).hexdigest()
    copied = {Path(entry["copy"]).name for entry in info["inputs"]}
    assert {"ALM.ini", "Parameters.csv", "Curves_no_VA.csv", "Unit_Linked_Policies.csv", "mortality.csv"} <= copied
    # The files of the other modes are not part of the run
    assert not {"Liability_Cashflow.csv", "Manager.csv", "Manager_Decisions.csv"} & copied
    assert "Main loop finished" in (run / "run.log").read_text(encoding="utf-8")

    # The output folder has the same results, with the policy history not zipped
    output = {path.name: path.read_bytes() for path in (working_folder / "Output").iterdir() if path.is_file()}
    with zipfile.ZipFile(run / "Output" / "UL_Policy_History.zip") as archive:
        assert archive.read("UL_Policy_History.csv") == output.pop("UL_Policy_History.csv")
    assert output == {path.name: path.read_bytes() for path in (run / "Output").iterdir() if path.suffix != ".zip"}
    assert f"Run {run.name}, OSEM 0.1.0, commit b466939".encode() in output["Report.html"]
    # Who ran the model stays out of the results, which can be published
    assert not any(b"ana" in output[name] for name in ("Run.csv", "Results.csv")) and b'"ana"' not in output["Report.html"]


@pytest.mark.parametrize("values", [
    {"liability_mode": "cashflow"}, {"liability_mode": "unit_linked"}, {"liability_mode": "cashflow", "scenario": "all"},
    {"liability_mode": "cashflow", "manager_mode": "replay"},
])
def test_a_run_can_be_repeated_from_a_copy_of_its_folder(
    working_folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, values: dict[str, str]
) -> None:
    _set_parameters(working_folder, **values)
    inputs = working_folder / FIXTURE_INPUT
    scenarios = (inputs / "Scenarios.csv").read_text(encoding="utf-8-sig").splitlines()[0]
    (inputs / "Scenarios.csv").write_text(f"{scenarios}\ncrash,29/04/2025,-0.3,-0.3,,\n", encoding="utf-8")
    (inputs / "Manager_Decisions.csv").write_text(
        "Date,Equity,Corporate_Bond,Government_Bond,Total_Return_Index,Reason\n"
        "29/04/2024,0.2,0.3,0.4,0.1,\n29/04/2025,0.3,0.2,0.4,0.1,\n", encoding="utf-8"
    )
    osem.main.main()
    [run] = _runs(working_folder)
    copy = tmp_path / "repeat"
    shutil.copytree(run, copy)
    shutil.rmtree(copy / "Output")
    # Only the copies are left, so the second run cannot read the first inputs
    shutil.rmtree(inputs)

    monkeypatch.chdir(copy)
    osem.main.main()

    first = {path.relative_to(run): path.read_bytes() for path in run.rglob("Results.csv")}
    assert len(first) == (2 if values.get("scenario") == "all" else 1)
    assert {path: (copy / path).read_bytes() for path in first} == first


def test_the_next_run_does_not_touch_the_one_before(working_folder: Path) -> None:
    scenarios = working_folder / FIXTURE_INPUT / "Scenarios.csv"
    with open(scenarios, "a", encoding="utf-8") as scenario_file:
        scenario_file.write("crash,29/04/2025,-0.3,-0.3,,\n")
    _set_parameters(working_folder, scenario="all", liability_mode="unit_linked")
    osem.main.main()
    [first] = _runs(working_folder)
    before = {path: path.read_bytes() for path in first.rglob("*") if path.is_file()}
    assert first / "Output" / "Scenarios" / "crash" / "Report.html" in before
    (working_folder / "Output" / "Notes.txt").write_text("mine", encoding="utf-8")

    _set_parameters(working_folder, scenario="none", liability_mode="cashflow")
    osem.main.main()

    assert len(_runs(working_folder)) == 2
    assert {path: path.read_bytes() for path in first.rglob("*") if path.is_file()} == before
    # Nothing of the first run is left between the results of the second, and a file of the user stays
    assert sorted(path.name for path in (working_folder / "Output").iterdir()) == [
        "Allocation_Bands.csv", "Manager_Decisions.csv", "New_Bonds.csv", "Notes.txt", "Report.html", "Results.csv",
        "Run.csv", "Runs", "Scenario.csv",
    ]


# ---------- runs that do not go well ----------

def test_main_keeps_a_run_whose_assets_run_out(working_folder: Path) -> None:
    (working_folder / FIXTURE_INPUT / "Liability_Cashflow.csv").write_text(
        "Liability_Date,Liability_Size\n29/04/2025,9000000\n", encoding="utf-8"
    )
    _set_parameters(working_folder, liability_mode="cashflow")

    with pytest.raises(AssetsExhaustedError):
        osem.main.main()

    [run] = _runs(working_folder)
    assert _run_info(run)["status"] == "assets ran out"
    assert len(pd.read_csv(run / "Output" / "Results.csv")) == 3
    assert (working_folder / "Output" / "Results.csv").read_bytes() == (run / "Output" / "Results.csv").read_bytes()


def _record(folder: Path) -> Any:
    source = folder / "input.csv"
    source.write_text("start", encoding="utf-8")
    return record_run([str(source)], str(folder / "Output"), str(folder / "Output" / "Runs"))


def test_a_run_that_stops_before_its_first_results_leaves_the_output_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "Output").mkdir()
    (tmp_path / "Output" / "Results.csv").write_text("the run before", encoding="utf-8")

    with pytest.raises(KeyboardInterrupt):
        with _record(tmp_path):
            assert _run_info(_runs(tmp_path)[0])["status"] == "running"
            raise KeyboardInterrupt

    info = _run_info(_runs(tmp_path)[0])
    assert info["status"].startswith("stopped: KeyboardInterrupt") and info["finished"]
    assert (tmp_path / "Output" / "Results.csv").read_text(encoding="utf-8") == "the run before"


def test_an_input_that_changes_during_the_run_is_listed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)

    with _record(tmp_path) as run:
        (tmp_path / "input.csv").write_text("changed", encoding="utf-8")

    assert _run_info(run.folder)["inputs_changed_during_run"] == [str(tmp_path / "input.csv")]
    assert (run.folder / "input.csv").read_text(encoding="utf-8") == "start"
    assert "Changed while the model was running" in (run.folder / "run.log").read_text(encoding="utf-8")


def test_the_results_are_kept_when_the_output_folder_is_locked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # As on Windows when Results.csv is open in Excel
    def locked(run_output: Path, output_path: Path) -> None:
        raise PermissionError("Results.csv is used by another process")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(osem.RunRecordClass, "_update_output", locked)

    with pytest.raises(RuntimeError, match="The results are safe in .*Runs"):
        with _record(tmp_path) as run:
            (run.output_path / "Results.csv").write_text("results", encoding="utf-8")

    [folder] = _runs(tmp_path)
    assert _run_info(folder)["status"] == "completed"
    assert (folder / "Output" / "Results.csv").read_text(encoding="utf-8") == "results"


def test_an_input_outside_the_working_folder_is_copied_too(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "work").mkdir()
    monkeypatch.chdir(tmp_path / "work")

    with _record(tmp_path) as run:
        pass

    [entry] = run.inputs
    assert entry["copy"].startswith("Outside/") and entry["copy"].endswith("/input.csv")
    assert (run.folder / entry["copy"]).read_text(encoding="utf-8") == "start"
    assert "To repeat the run from its folder, first change the paths" in (run.folder / "run.log").read_text(encoding="utf-8")


def test_runs_in_the_same_second_get_their_own_folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    folders: set[Path] = set()
    for _ in range(3):
        with _record(tmp_path) as run:
            folders.add(run.folder)

    assert len(folders) == 3


def test_a_user_without_a_name_is_unknown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # As in a container on a server, whose user is not in the list of users
    def no_name() -> str:
        raise KeyError("getpwuid(): uid not found: 1234")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(osem.RunRecordClass.getpass, "getuser", no_name)

    with _record(tmp_path) as run:
        pass

    assert _run_info(run.folder)["user"] == "unknown"


# ---------- the version of the code ----------

@pytest.fixture
def package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # A small package in place of the real one, in a folder that is not a Git repository
    folder = tmp_path / "repository" / "osem"
    folder.mkdir(parents=True)
    (folder / "RunRecordClass.py").write_bytes(b"a = 1\nb = 2\n")
    monkeypatch.setattr(osem.RunRecordClass, "__file__", str(folder / "RunRecordClass.py"))
    return folder


def _git(package: Path, *arguments: str) -> str:
    identity = ("-c", "user.name=Test", "-c", "user.email=test@example.com", "-c", "commit.gpgsign=false")
    return subprocess.run(
        ["git", "-C", str(package.parent), *identity, *arguments], check=True, capture_output=True, encoding="utf-8"
    ).stdout.strip()


def test_code_version_follows_git(package: Path) -> None:
    if shutil.which("git") is None:
        pytest.skip("Git is not installed")
    _git(package, "init")
    assert get_code_version().commit is None  # The package is not in the repository yet
    _git(package, "add", ".")
    _git(package, "commit", "-m", "First")
    commit = _git(package, "rev-parse", "HEAD")

    committed = get_code_version()
    assert committed == CodeVersion(osem.__version__, committed.checksum, commit, False)
    assert committed.is_committed()

    # A change outside the package, such as another input, is not a change of the code
    (package.parent / "Parameters.csv").write_text("scenario,none\n", encoding="utf-8")
    assert get_code_version() == committed
    # A new module is one, also before Git knows it
    (package / "NewClass.py").write_text("c = 3\n", encoding="utf-8")
    changed = get_code_version()
    assert (changed.commit, changed.has_changes, changed.is_committed()) == (commit, True, False)
    assert changed.checksum != committed.checksum


def test_code_version_without_git(package: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def not_installed(*arguments: Any, **options: Any) -> None:
        raise FileNotFoundError("git")

    monkeypatch.setattr(osem.RunRecordClass.subprocess, "run", not_installed)
    code = get_code_version()
    assert (code.commit, code.has_changes, code.is_committed()) == (None, None, False)

    # The same code with the line endings of Windows, and after Python has compiled it
    (package / "RunRecordClass.py").write_bytes(b"a = 1\r\nb = 2\r\n")
    (package / "__pycache__").mkdir()
    (package / "__pycache__" / "RunRecordClass.pyc").write_bytes(b"compiled")
    assert get_code_version() == code

    # Without a commit, the code itself is kept with the run
    monkeypatch.chdir(tmp_path)
    with _record(tmp_path) as run:
        pass
    with zipfile.ZipFile(run.folder / "code.zip") as archive:
        assert archive.namelist() == ["osem/RunRecordClass.py"]


def test_run_file_marks_uncommitted_changes(tmp_path: Path) -> None:
    started = datetime(2026, 12, 27, 21, 1, 45, tzinfo=timezone.utc)
    RunRecord(Path("2026-12-27_210145"), started, CodeVersion("0.1.0", "ab" * 32, COMMIT, True)).save_run_file(tmp_path)

    assert describe_run(tmp_path) == "Run 2026-12-27_210145, OSEM 0.1.0, commit b466939 with uncommitted changes"
