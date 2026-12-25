"""Dependency-free prompt filter used before the live CI job receives credentials."""

import argparse
import os
from pathlib import Path


def changed(base: Path, candidate: Path) -> bool:
    if base.is_symlink() or candidate.is_symlink():
        return True

    def files(root):
        return {
            p.relative_to(root).as_posix(): p
            for p in root.rglob("*")
            if p.is_file() or p.is_symlink()
        }

    old, new = files(base), files(candidate)
    if old.keys() != new.keys():
        return True
    return any(
        old[name].is_symlink()
        or new[name].is_symlink()
        or old[name].read_bytes() != new[name].read_bytes()
        for name in old
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    args = parser.parse_args()
    value = "true" if changed(args.base, args.candidate) else "false"
    if output := os.environ.get("GITHUB_OUTPUT"):
        with Path(output).open("a", encoding="utf-8") as file:
            file.write(f"changed={value}\n")
    print(f"Prompt directory changed: {value}")


if __name__ == "__main__":
    main()
