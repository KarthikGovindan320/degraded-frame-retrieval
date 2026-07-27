import subprocess
import sys
from pathlib import Path

import pytest
from scripts.check_no_attribution import DENYLIST_TERMS

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
NO_COMMENTS_HOOK = REPOSITORY_ROOT / "scripts" / "check_no_comments.py"
NO_ATTRIBUTION_HOOK = REPOSITORY_ROOT / "scripts" / "check_no_attribution.py"


def run_hook(
    hook: Path, arguments: list[str], cwd: Path = REPOSITORY_ROOT
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(hook), *arguments],
        capture_output=True,
        text=True,
        cwd=cwd,
    )


def initialise_repository_with_commit(directory: Path, subject: str) -> None:
    commands = [
        ["git", "init", "-b", "main"],
        ["git", "config", "user.name", "Repository Owner"],
        ["git", "config", "user.email", "owner@example.invalid"],
    ]
    for command in commands:
        subprocess.run(command, cwd=directory, check=True, capture_output=True)
    (directory / "value.py").write_text("value: int = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=directory, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "--no-verify", "-m", subject],
        cwd=directory,
        check=True,
        capture_output=True,
    )


def write_source(directory: Path, name: str, source: str) -> Path:
    path = directory / name
    path.write_text(source, encoding="utf-8")
    return path


def test_no_comments_hook_rejects_an_inline_comment(tmp_path: Path) -> None:
    offender = write_source(tmp_path, "inline.py", "value: int = 1  # explanation\n")
    assert run_hook(NO_COMMENTS_HOOK, [str(offender)]).returncode == 1


def test_no_comments_hook_rejects_a_module_docstring(tmp_path: Path) -> None:
    offender = write_source(tmp_path, "module_doc.py", '"""Module summary."""\n\nvalue: int = 1\n')
    assert run_hook(NO_COMMENTS_HOOK, [str(offender)]).returncode == 1


def test_no_comments_hook_rejects_a_function_docstring(tmp_path: Path) -> None:
    source = 'def compute() -> int:\n    """Return a number."""\n    return 1\n'
    offender = write_source(tmp_path, "function_doc.py", source)
    assert run_hook(NO_COMMENTS_HOOK, [str(offender)]).returncode == 1


def test_no_comments_hook_permits_a_shebang(tmp_path: Path) -> None:
    permitted = write_source(tmp_path, "shebang.py", "#!/usr/bin/env python3\nvalue: int = 1\n")
    assert run_hook(NO_COMMENTS_HOOK, [str(permitted)]).returncode == 0


def test_no_comments_hook_accepts_the_project_sources() -> None:
    tracked = [str(path) for path in (REPOSITORY_ROOT / "src").rglob("*.py")]
    assert run_hook(NO_COMMENTS_HOOK, tracked).returncode == 0


@pytest.mark.parametrize("denylisted_term", DENYLIST_TERMS)
def test_no_attribution_hook_rejects_each_denylisted_term_in_file_content(
    denylisted_term: str, tmp_path: Path
) -> None:
    offender = write_source(tmp_path, "banner.py", f'BANNER: str = "{denylisted_term}"\n')
    result = run_hook(NO_ATTRIBUTION_HOOK, [str(offender)])
    assert result.returncode == 1
    assert f"{offender}:1:" in result.stdout


def test_no_attribution_hook_rejects_a_denylisted_term_in_a_filename(tmp_path: Path) -> None:
    forbidden = write_source(tmp_path, f"{DENYLIST_TERMS[0]}_notes.py", "value: int = 1\n")
    result = run_hook(NO_ATTRIBUTION_HOOK, [str(forbidden)])
    assert result.returncode == 1
    assert "in filename" in result.stdout


def test_no_attribution_hook_exempts_the_ignore_file_that_must_name_the_terms() -> None:
    assert run_hook(NO_ATTRIBUTION_HOOK, [".gitignore"]).returncode == 0


def test_no_attribution_hook_exempts_its_own_denylist_definition() -> None:
    assert run_hook(NO_ATTRIBUTION_HOOK, ["scripts/check_no_attribution.py"]).returncode == 0


def test_no_attribution_hook_exempts_the_precommit_configuration() -> None:
    assert run_hook(NO_ATTRIBUTION_HOOK, [".pre-commit-config.yaml"]).returncode == 0


def test_no_attribution_hook_accepts_the_project_sources() -> None:
    tracked = [str(path) for path in (REPOSITORY_ROOT / "src").rglob("*.py")]
    assert run_hook(NO_ATTRIBUTION_HOOK, tracked).returncode == 0


def test_no_attribution_hook_accepts_the_actual_project_history() -> None:
    assert run_hook(NO_ATTRIBUTION_HOOK, ["--commit-range", "HEAD"]).returncode == 0


def test_no_attribution_hook_rejects_a_denylisted_term_in_a_commit_subject(
    tmp_path: Path,
) -> None:
    initialise_repository_with_commit(tmp_path, f"chore: acknowledge {DENYLIST_TERMS[0]}")
    result = run_hook(NO_ATTRIBUTION_HOOK, ["--commit-range", "HEAD"], cwd=tmp_path)
    assert result.returncode == 1
    assert "in commit" in result.stdout


def test_no_attribution_hook_accepts_a_clean_commit_subject(tmp_path: Path) -> None:
    initialise_repository_with_commit(tmp_path, "chore: add a value")
    assert run_hook(NO_ATTRIBUTION_HOOK, ["--commit-range", "HEAD"], cwd=tmp_path).returncode == 0


def test_no_attribution_hook_tolerates_a_repository_without_commits(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-b", "main"], cwd=tmp_path, check=True, capture_output=True)
    assert run_hook(NO_ATTRIBUTION_HOOK, ["--commit-range", "HEAD"], cwd=tmp_path).returncode == 0
