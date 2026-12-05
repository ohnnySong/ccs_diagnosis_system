#!/usr/bin/env python3
"""Restore per-image WTW values into a derived CCS training manifest.

The source manifest is the authority for WTW provenance. The derived manifest
may add task-specific fields, but it must not replace matched WTW values with
the protocol default.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any


MATCHED_SOURCES = {"embedded_filename", "patient_database"}
ALLOWED_SOURCES = MATCHED_SOURCES | {"protocol_default"}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def prepare(source_path: Path, derived_path: Path, output_path: Path, audit_path: Path) -> None:
    source_rows = _read_jsonl(source_path)
    derived_rows = _read_jsonl(derived_path)
    source_by_id = {str(row["sample_id"]): row for row in source_rows}
    if len(source_by_id) != len(source_rows):
        raise ValueError("source manifest contains duplicate sample_id values")
    if {str(row["sample_id"]) for row in derived_rows} != set(source_by_id):
        raise ValueError("source and derived manifests do not contain the same samples")

    restored: list[dict[str, Any]] = []
    changed = 0
    for row in derived_rows:
        source = source_by_id[str(row["sample_id"])]
        source_name = str(source.get("wtw_source"))
        source_wtw = float(source["wtw_mm"])
        if source_name not in ALLOWED_SOURCES:
            raise ValueError(f"unsupported WTW source: {source_name}")
        if not 8.0 <= source_wtw <= 15.0:
            raise ValueError("WTW value is outside the prespecified physiologic range")
        updated = dict(row)
        if float(updated.get("wtw_mm", 11.3)) != source_wtw or updated.get("wtw_source") != source_name:
            changed += 1
        updated["wtw_mm"] = source_wtw
        updated["wtw_source"] = source_name
        updated["wtw_match_status"] = source.get("wtw_match_status")
        updated["wtw_match_basis"] = source.get("wtw_match_basis")
        restored.append(updated)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as stream:
        for row in restored:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    source_counts = Counter(str(row["wtw_source"]) for row in restored)
    split_counts = Counter(str(row["split"]) for row in restored)
    values = [float(row["wtw_mm"]) for row in restored]
    audit = {
        "schema_version": "ccs.wtw-restoration.v1",
        "records": len(restored),
        "records_changed_from_derived_manifest": changed,
        "split_counts": dict(sorted(split_counts.items())),
        "wtw_source_counts": dict(sorted(source_counts.items())),
        "matched_wtw_records": sum(source_counts[name] for name in MATCHED_SOURCES),
        "protocol_default_records": source_counts["protocol_default"],
        "wtw_min_mm": min(values),
        "wtw_max_mm": max(values),
        "unique_wtw_values": len(set(values)),
        "test_accessed": False,
    }
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--derived", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.derived, args.output, args.audit)


if __name__ == "__main__":
    main()
