import argparse
import subprocess
import sys
from pathlib import Path
from typing import Final

DENYLIST_TERMS: Final[tuple[str, ...]] = (
    "claude",
    "anthropic",
    "co-authored-by",
    "generated with",
    "copilot",
    "chatgpt",
    "openai",
    "ai-generated",
    "ai assisted",
)

PATHS_REQUIRED_TO_NAME_THE_DENYLIST_TERMS: Final[frozenset[str]] = frozenset(
    {
        ".gitignore",
        ".pre-commit-config.yaml",
        "scripts/check_no_attribution.py",
    }
)

COMMIT_RECORD_SEPARATOR: Final[str] = "\x00"
COMMIT_LOG_FORMAT: Final[str] = "%H%n%an%n%ae%n%cn%n%ce%n%B%x00"


def offending_terms_in(text: str) -> list[str]:
    lowered = text.lower()
    return [term for term in DENYLIST_TERMS if term in lowered]


def normalize_path_for_exemption(path: str) -> str:
    return Path(path).as_posix().removeprefix("./")


def scan_file_contents(paths: list[str]) -> list[str]:
    failures: list[str] = []
    for path in paths:
        normalized = normalize_path_for_exemption(path)
        for term in offending_terms_in(normalized):
            failures.append(f"{path}: attribution term not permitted in filename: {term!r}")
        if normalized in PATHS_REQUIRED_TO_NAME_THE_DENYLIST_TERMS:
            continue
        candidate = Path(path)
        if not candidate.is_file():
            continue
        try:
            content = candidate.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for number, line in enumerate(content.splitlines(), start=1):
            for term in offending_terms_in(line):
                failures.append(f"{path}:{number}: attribution term not permitted: {term!r}")
    return failures


def git_reference_exists(reference: str) -> bool:
    completed = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", reference],
        capture_output=True,
        text=True,
    )
    return completed.returncode == 0


def resolve_outgoing_commit_range(requested_range: str) -> str:
    upstream, separator, head = requested_range.partition("..")
    if not separator:
        return requested_range
    if git_reference_exists(upstream):
        return requested_range
    return head or "HEAD"


def read_commit_records(commit_range: str) -> list[str]:
    if not git_reference_exists("HEAD"):
        return []
    completed = subprocess.run(
        ["git", "log", f"--format={COMMIT_LOG_FORMAT}", commit_range],
        capture_output=True,
        text=True,
        check=True,
    )
    return [
        record.strip()
        for record in completed.stdout.split(COMMIT_RECORD_SEPARATOR)
        if record.strip()
    ]


def scan_commit_range(commit_range: str) -> list[str]:
    failures: list[str] = []
    for record in read_commit_records(resolve_outgoing_commit_range(commit_range)):
        lines = record.splitlines()
        if not lines:
            continue
        commit_sha = lines[0]
        for line in lines[1:]:
            for term in offending_terms_in(line):
                failures.append(f"{commit_sha}: attribution term not permitted in commit: {term!r}")
    return failures


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="check_no_attribution")
    parser.add_argument("paths", nargs="*")
    parser.add_argument("--commit-range", default=None)
    return parser


def main(argv: list[str]) -> int:
    arguments = build_argument_parser().parse_args(argv)
    failures: list[str] = []
    if arguments.commit_range is not None:
        failures.extend(scan_commit_range(arguments.commit_range))
    failures.extend(scan_file_contents(arguments.paths))
    for failure in failures:
        print(failure)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
