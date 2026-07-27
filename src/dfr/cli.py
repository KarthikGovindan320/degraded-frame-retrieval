import argparse
import sys

from dfr import __version__


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dfr")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_subparsers(dest="command", metavar="command")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_argument_parser()
    arguments = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if arguments.command is None:
        parser.print_usage()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
