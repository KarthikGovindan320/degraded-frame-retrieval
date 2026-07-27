import ast
import io
import sys
import tokenize
from pathlib import Path
from typing import TypeAlias, TypeGuard

SHEBANG_PREFIX = "#!"

DocstringNode: TypeAlias = ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef


def find_comment_lines(source: str) -> list[int]:
    lines: list[int] = []
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT and not token.string.startswith(SHEBANG_PREFIX):
            lines.append(token.start[0])
    return lines


def bears_a_docstring_slot(node: ast.AST) -> TypeGuard[DocstringNode]:
    return isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef)


def find_docstring_lines(source: str) -> list[int]:
    tree = ast.parse(source)
    lines: list[int] = []
    for node in ast.walk(tree):
        if bears_a_docstring_slot(node) and ast.get_docstring(node) is not None and node.body:
            lines.append(node.body[0].lineno)
    return lines


def find_unparseable_source_failure(path: str, error: Exception) -> str:
    return f"{path}: could not be parsed for comment checking: {error}"


def check_path(path: str) -> list[str]:
    source = Path(path).read_text(encoding="utf-8")
    try:
        offending_lines = find_comment_lines(source) + find_docstring_lines(source)
    except (SyntaxError, tokenize.TokenError, IndentationError) as error:
        return [find_unparseable_source_failure(path, error)]
    return [
        f"{path}:{line}: comment or docstring not permitted" for line in sorted(offending_lines)
    ]


def main(paths: list[str]) -> int:
    failures: list[str] = []
    for path in paths:
        failures.extend(check_path(path))
    for failure in failures:
        print(failure)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
