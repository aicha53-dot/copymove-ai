"""Compare protected phase-0 files against the private pre-change inventory."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(inventory):
    before = json.loads(inventory.read_text(encoding="utf8"))
    current = {}
    for name in before:
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT):
            raise ValueError(name)
        current[name] = digest(path) if path.is_file() else None
    changes = sorted(k for k in current if current[k] != before[k])
    additions = sorted(p.relative_to(ROOT).as_posix() for folder in ["data", "models", "results/inference"]
                       for p in (ROOT / folder).rglob("*")
                       if p.is_file() and p.relative_to(ROOT).as_posix() not in before)
    report = dict(checked=len(before), changed_or_missing=changes, additions=additions,
                  algorithm="SHA-256", files={}, groups={})
    for prefix in ("data/raw/comofod/", "data/raw/coverage/", "data/raw/casia_cmfd/",
                   "data/processed/", "models/", "results/", "app/", "src/", "tests/", "notebooks/", "docs/"):
        keys = sorted(k for k in before if k.startswith(prefix))

        def group_hash(table):
            rows = "".join(f"{table[k]}  {k}\n" for k in keys)
            return hashlib.sha256(rows.encode("utf8")).hexdigest()

        report["groups"][prefix] = dict(count=len(keys), before=group_hash(before), after=group_hash(current))
    for k in before:
        if not k.startswith("data/raw/"):
            report["files"][k] = dict(before=before[k], after=current[k])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("inventory", type=Path)
    report = verify(parser.parse_args().inventory)
    print(json.dumps(report, indent=2))
    if report["changed_or_missing"] or report["additions"]:
        raise SystemExit(1)
