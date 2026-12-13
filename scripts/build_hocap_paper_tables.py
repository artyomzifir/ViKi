"""Regenerate thesis HO-Cap detail tables from the protected JSON snapshot."""

from __future__ import annotations

import argparse

from viki.benchmark import OUTPUT, build_tables


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    generated = build_tables()
    if args.check:
        if OUTPUT.read_text(encoding="utf-8") != generated:
            raise SystemExit("HO-Cap thesis tables differ from archived metrics")
    else:
        OUTPUT.write_text(generated, encoding="utf-8")
        print(OUTPUT)


if __name__ == "__main__":
    main()
