import getpass
import hashlib
import json
import logging
import os
import platform
import shutil
import subprocess
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import pandas as pd

import osem
from osem.ComparisonClass import COMPARISON_FILE, COMPARISON_PAGE, SCENARIO_FOLDER
from osem.MainLoop import AssetsExhaustedError
from osem.ReportClass import (
    ALLOCATION_BANDS_FILE,
    MANAGER_DECISIONS_FILE,
    NEW_BONDS_FILE,
    POLICY_HISTORY_FILE,
    POLICY_HISTORY_ZIP,
    REPORT_FILE,
    RESULTS_FILE,
    RUN_FILE,
    SCENARIO_FILE,
)
from osem.logging_utils import DEFAULT_FORMAT, PACKAGE_LOGGER, get_file_logger

logger = get_file_logger(__name__, "ALM.log")

RUN_INFO_FILE = "run_info.json"
RUN_LOG_FILE = "run.log"
CODE_FILE = "code.zip"
CONFIGURATION_FILE = "ALM.ini"
# In the folder of a run, the results have this name whatever output_path in ALM.ini is
RESULTS_FOLDER = "Output"
# Where the folder of a run keeps the input files that are outside the working folder
OUTSIDE_FOLDER = "Outside"

# Every file that a run writes into a folder with results. Only these are removed from the output
# folder before the results of the next run go there, so a file of the user stays
RESULT_FILES = (
    RESULTS_FILE, NEW_BONDS_FILE, MANAGER_DECISIONS_FILE, SCENARIO_FILE, RUN_FILE, ALLOCATION_BANDS_FILE,
    POLICY_HISTORY_FILE, REPORT_FILE, COMPARISON_FILE, COMPARISON_PAGE,
)

# The packages that can change the results, or the answers of an LLM manager
RECORDED_PACKAGES = ("numpy", "pandas", "python-dateutil", "anthropic", "pydantic")


@dataclass(frozen=True)
class CodeVersion:
    """
    Which code a run was made with.

    Parameters
    ----------
    osem_version: str
        The version number of OSEM. Ex. osem_version = "0.1.0"
    checksum: str
        The SHA-256 checksum of the code of the osem package. The same code gives the same
        checksum on every computer, also without Git
    commit: Optional[str]
        The Git commit, or None if Git is not installed or the code is not in a Git repository
    has_changes: Optional[bool]
        True if the code of the osem package differs from the commit; None if there is no commit
    """
    osem_version: str
    checksum: str
    commit: Optional[str] = None
    has_changes: Optional[bool] = None

    def is_committed(self) -> bool:
        """
        Tell if the commit alone is enough to find the code again.

        Parameters
        ----------
        self: CodeVersion instance
            The code of interest

        Returns
        -------
        bool
            False if there is no commit, or if the code was changed after it
        """
        return self.commit is not None and self.has_changes is False


@dataclass
class RunRecord:
    """
    The folder that keeps one run, with everything that is needed to trace and repeat it.

    Parameters
    ----------
    folder: Path
        The folder of the run. Ex. folder = Path("Output/Runs/2026-12-27_210145")
    started: datetime
        When the run started, with its time zone
    code: CodeVersion
        The code that the run was made with
    inputs: List[Dict[str, str]]
        For every input file its path, its copy in the folder and its SHA-256 checksum
    """
    folder: Path
    started: datetime
    code: CodeVersion
    inputs: List[Dict[str, str]] = field(default_factory=lambda: [])

    @property
    def output_path(self) -> Path:
        """
        Give the folder with the results of the run.

        Parameters
        ----------
        self: RunRecord instance
            The run of interest

        Returns
        -------
        Path
            The folder. Ex. Output/Runs/2026-12-27_210145/Output
        """
        return self.folder / RESULTS_FOLDER

    def save_run_file(self, output_path: Path) -> None:
        """
        Write Run.csv next to the results, so that the report can name the run and its code. It
        does not say who ran the model, because results are often shared or published.

        Parameters
        ----------
        self: RunRecord instance
            The run of interest
        output_path: Path
            The folder with the results. It must exist

        Returns
        -------
        None
        """
        pd.DataFrame([{
            "Run": self.folder.name,
            "Started": self.started.isoformat(timespec="seconds"),
            "OSEM_Version": self.code.osem_version,
            "Commit": self.code.commit or "",
            "Uncommitted_Changes": "" if self.code.has_changes is None else int(self.code.has_changes),
            "Code_Checksum": self.code.checksum,
        }]).to_csv(output_path / RUN_FILE, index=False)

    def save_run_info(self, status: str, finished: Optional[datetime] = None) -> None:
        """
        Write run_info.json: what the run was made with, by whom, and how it ended.

        Parameters
        ----------
        self: RunRecord instance
            The run of interest
        status: str
            How the run ended, or that it is still going
        finished: Optional[datetime]
            When the run ended, or None if it is still going

        Returns
        -------
        None
        """
        changed = [entry["file"] for entry in self.inputs if finished is not None and _has_changed(entry)]
        if changed:
            logger.warning(
                f"Changed while the model was running: {', '.join(changed)}. The copy in {self.folder} is the one "
                "from the start, so the results may not belong to it. Run the model again"
            )
        info = {
            "run": self.folder.name,
            "status": status,
            "started": self.started.isoformat(timespec="seconds"),
            "finished": finished.isoformat(timespec="seconds") if finished is not None else None,
            "user": _user_name(),
            "osem_version": self.code.osem_version,
            "commit": self.code.commit,
            "uncommitted_changes": self.code.has_changes,
            "code_checksum": self.code.checksum,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": _package_versions(),
            "inputs": self.inputs,
            "inputs_changed_during_run": changed,
        }
        (self.folder / RUN_INFO_FILE).write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _checksum(file_path: Path) -> str:
    """
    Calculate the fingerprint of a file, which shows if it was changed later.

    Parameters
    ----------
    file_path: Path
        The file

    Returns
    -------
    str
        The SHA-256 checksum
    """
    return hashlib.sha256(file_path.read_bytes()).hexdigest()


def _has_changed(entry: Dict[str, str]) -> bool:
    """
    Tell if an input file differs from what it was at the start of the run.

    Parameters
    ----------
    entry: Dict[str, str]
        The file as listed in RunRecord.inputs

    Returns
    -------
    bool
        True if it was changed, moved or removed
    """
    file_path = Path(entry["file"])
    return not file_path.is_file() or _checksum(file_path) != entry["sha256"]


def _user_name() -> str:
    """
    Find the name that the user of the computer is signed in with.

    Parameters
    ----------
    None

    Returns
    -------
    str
        The name, or "unknown" where there is none, as in some containers on a server
    """
    try:
        return getpass.getuser()
    except (OSError, KeyError, ImportError):
        return "unknown"


def _package_versions() -> Dict[str, str]:
    """
    List the installed versions of the packages that the results depend on.

    Parameters
    ----------
    None

    Returns
    -------
    Dict[str, str]
        The version by package, without the ones that are not installed
    """
    versions: Dict[str, str] = {}
    for package in RECORDED_PACKAGES:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            pass  # Only an LLM manager needs anthropic and pydantic
    return versions


def _code_files(package_folder: Path) -> List[Path]:
    """
    List the files of the osem package.

    Parameters
    ----------
    package_folder: Path
        The folder of the package

    Returns
    -------
    List[Path]
        Every file but the ones that Python writes itself, always in the same order
    """
    files = [path for path in package_folder.rglob("*") if path.is_file() and "__pycache__" not in path.parts]
    return sorted(files, key=lambda path: path.relative_to(package_folder).as_posix())


def _git(package_folder: Path, *arguments: str) -> Optional[str]:
    """
    Ask Git about the repository of the osem package. Only reads.

    Parameters
    ----------
    package_folder: Path
        The folder of the package
    arguments: str
        The Git command. Ex. "rev-parse", "HEAD"

    Returns
    -------
    Optional[str]
        What Git answers, or None if it is not installed or cannot answer
    """
    try:
        answer = subprocess.run(
            ["git", "--no-optional-locks", "-C", str(package_folder), *arguments],
            capture_output=True, encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL, timeout=30, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return answer.stdout.strip()


def get_code_version() -> CodeVersion:
    """
    Find out which code is running.

    Parameters
    ----------
    None

    Returns
    -------
    CodeVersion
        The version, the checksum and, where Git can be asked, the commit
    """
    package_folder = Path(__file__).resolve().parent
    checksum = hashlib.sha256()
    for file_path in _code_files(package_folder):
        checksum.update(file_path.relative_to(package_folder).as_posix().encode("utf-8") + b"\0")
        # Git writes other line endings on Windows than on Linux, which does not change the code
        checksum.update(file_path.read_bytes().replace(b"\r\n", b"\n") + b"\0")

    commit: Optional[str] = None
    has_changes: Optional[bool] = None
    # An installed package can be inside the repository of another project, which does not track it
    if _git(package_folder, "ls-files", "--", "."):
        commit = _git(package_folder, "rev-parse", "HEAD")
        changes = _git(package_folder, "status", "--porcelain", "--untracked-files=all", "--", ".")
        # If Git cannot tell, the code is kept as if it was changed
        has_changes = None if commit is None else changes != ""
    return CodeVersion(osem.__version__, checksum.hexdigest(), commit, has_changes)


def _save_code(zip_file: Path) -> None:
    """
    Save a copy of the code of the osem package.

    Parameters
    ----------
    zip_file: Path
        The file to write

    Returns
    -------
    None
    """
    package_folder = Path(__file__).resolve().parent
    with zipfile.ZipFile(zip_file, "w", zipfile.ZIP_DEFLATED) as archive:
        for file_path in _code_files(package_folder):
            archive.write(file_path, Path(package_folder.name) / file_path.relative_to(package_folder))


def _create_run_folder(runs_path: Path, started: datetime) -> Path:
    """
    Create an empty folder for a run, named after the time at which it starts.

    Parameters
    ----------
    runs_path: Path
        The folder with every run
    started: datetime
        When the run starts

    Returns
    -------
    Path
        The new folder. A run that starts in the same second as another one gets a number after the time
    """
    runs_path.mkdir(parents=True, exist_ok=True)
    name = f"{started:%Y-%m-%d_%H%M%S}"
    number = 1
    while True:
        folder = runs_path / (name if number == 1 else f"{name}_{number}")
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            number += 1


def _copy_inputs(input_files: List[str], folder: Path) -> List[Dict[str, str]]:
    """
    Copy ALM.ini and the input files into the folder of a run. A file in the working folder keeps
    its place, so the model can be run again from a copy of the run folder.

    Parameters
    ----------
    input_files: List[str]
        The files to copy
    folder: Path
        The folder of the run

    Returns
    -------
    List[Dict[str, str]]
        For every file its path, its copy in the folder and its checksum
    """
    working_folder = Path.cwd()
    entries: List[Dict[str, str]] = []
    outside: List[str] = []
    for input_file in input_files:
        source = Path(os.path.abspath(input_file))
        if source.is_relative_to(working_folder):
            place = source.relative_to(working_folder)
        else:
            # Without the drive, or the first slash, the whole path can be a folder name
            place = Path(OUTSIDE_FOLDER, *source.parts[1:])
            outside.append(str(source))
        copy = folder / place
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, copy)
        entries.append({"file": str(source), "copy": place.as_posix(), "sha256": _checksum(copy)})
    if outside:
        logger.warning(
            f"{len(outside)} input files are outside the working folder. Their copies are in {folder / OUTSIDE_FOLDER}. "
            "To repeat the run from its folder, first change the paths in ALM.ini and Parameters.csv to them"
        )
    return entries


def _update_output(run_output: Path, output_path: Path) -> None:
    """
    Replace the results in the output folder by those of a run. Removes every result of an earlier
    run first, so that the folder never mixes two runs. Files of the user stay.

    Parameters
    ----------
    run_output: Path
        The folder with the results of the run
    output_path: Path
        The output folder set in ALM.ini

    Returns
    -------
    None
    """
    scenario_folders = [path for path in (output_path / SCENARIO_FOLDER).glob("*") if path.is_dir()]
    for folder in (output_path, *scenario_folders):
        for name in RESULT_FILES:
            (folder / name).unlink(missing_ok=True)
    for folder in (*scenario_folders, output_path / SCENARIO_FOLDER):
        if folder.is_dir() and not any(folder.iterdir()):
            folder.rmdir()
    shutil.copytree(run_output, output_path, dirs_exist_ok=True)


def _zip_policy_histories(run_output: Path) -> None:
    """
    Zip every UL_Policy_History.csv of a run, which makes it about ten times smaller.

    Parameters
    ----------
    run_output: Path
        The folder with the results of the run

    Returns
    -------
    None
    """
    for history in list(run_output.rglob(POLICY_HISTORY_FILE)):
        with zipfile.ZipFile(history.with_name(POLICY_HISTORY_ZIP), "w", zipfile.ZIP_DEFLATED) as archive:
            archive.write(history, history.name)
        history.unlink()


def _finish_run(run: RunRecord, status: str, output_path: Path) -> None:
    """
    Complete the folder of a run that has ended, and copy its results to the output folder.

    Parameters
    ----------
    run: RunRecord
        The run that ended
    status: str
        How it ended
    output_path: Path
        The output folder set in ALM.ini

    Returns
    -------
    None

    Raises
    ------
    RuntimeError
        If the output folder cannot be updated, usually because one of its files is open in Excel
    """
    run.save_run_info(status, datetime.now().astimezone())
    try:
        # A run that stopped before its first results leaves those of the run before it
        if (run.output_path / RESULTS_FILE).exists():
            _update_output(run.output_path, output_path)
    except OSError as error:
        raise RuntimeError(
            f"The results are safe in {run.output_path}, but {output_path} could not be updated and can now have "
            f"files of two runs. Close every file in it and copy the results there. Details: {error}"
        ) from error
    finally:
        _zip_policy_histories(run.output_path)
    logger.info(f"The run is kept in {run.folder}")


@contextmanager
def record_run(input_files: List[str], output_path: str, runs_path: str) -> Iterator[RunRecord]:
    """
    Keep a run in a folder of its own: copies of its inputs, the version of the code, its log and
    its results. When the run ends, also because of an error, its results are copied to the output
    folder. Use it in a with statement around the run, which writes its results to the output_path
    of the record.

    Parameters
    ----------
    input_files: List[str]
        ALM.ini and every input file that the run uses
    output_path: str
        The output folder set in ALM.ini, which always has the results of the latest run
    runs_path: str
        The folder with every run, set in ALM.ini

    Yields
    ------
    RunRecord
        The record of the run

    Raises
    ------
    RuntimeError
        If the output folder cannot be updated. The folder of the run is then complete
    """
    started = datetime.now().astimezone()
    folder = _create_run_folder(Path(runs_path), started)
    log_handler = logging.FileHandler(folder / RUN_LOG_FILE, encoding="utf-8")
    log_handler.setLevel(logging.INFO)  # The DEBUG lines are only in the Logs folder
    log_handler.setFormatter(logging.Formatter(DEFAULT_FORMAT))
    package_logger = logging.getLogger(PACKAGE_LOGGER)
    package_logger.addHandler(log_handler)
    try:
        run = RunRecord(folder, started, get_code_version(), _copy_inputs(input_files, folder))
        if not run.code.is_committed():
            _save_code(folder / CODE_FILE)
        run.output_path.mkdir()
        run.save_run_file(run.output_path)
        run.save_run_info("running")
        logger.info(f"Run {folder.name} started")
        try:
            yield run
        except BaseException as error:  # Also when the user stops the run with Ctrl+C
            if isinstance(error, AssetsExhaustedError):
                status = "assets ran out"
            else:
                status = f"stopped: {type(error).__name__}: {error}"
            logger.error(f"The run ended early, {status}")
            try:
                _finish_run(run, status, Path(output_path))
            except (OSError, RuntimeError) as finish_error:
                logger.error(str(finish_error))  # The reason why the run ended matters more
            raise
        _finish_run(run, "completed", Path(output_path))
    finally:
        package_logger.removeHandler(log_handler)
        log_handler.close()
