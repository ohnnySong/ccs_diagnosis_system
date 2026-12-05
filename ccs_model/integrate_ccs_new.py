#!/usr/bin/env python3
"""Integrate a privacy-bearing CCS intake archive into a new local dataset.

The historical v2 manifests and test lock remain byte-for-byte unchanged. New
images are content-addressed, filenames are removed from public manifests, and
all outputs live under ignored private storage.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import hmac
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
import unicodedata
from zipfile import ZipFile, ZipInfo

from PIL import Image, ImageOps


BASE_PREFIX = "CCS-PCO-v2/"
BASE_MANIFEST = BASE_PREFIX + "data/processed/current_delivery_v2/legacy_overlap_manifest.v2.jsonl"
BASE_DEVELOPMENT = BASE_PREFIX + "data/processed/current_delivery_v2/legacy_overlap_development_manifest.v2.jsonl"
BASE_TEST_LOCK = BASE_PREFIX + "data/processed/current_delivery_v2/legacy_overlap_test_lock_manifest.v2.jsonl"
BASE_SECRET = BASE_PREFIX + ".files/ingest_hmac_v2.key"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SOURCE_ID = "ccs-new-20260819"


def _jsonl(data: bytes) -> list[dict[str, object]]:
    return [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.parent.chmod(0o700)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    path.chmod(0o600)


def _safe_image_entries(archive: ZipFile) -> list[ZipInfo]:
    entries = []
    seen: set[str] = set()
    for info in archive.infolist():
        if info.is_dir() or PurePosixPath(info.filename).suffix.lower() not in IMAGE_SUFFIXES:
            continue
        path = PurePosixPath(info.filename.replace("\\", "/"))
        if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
            raise ValueError("unsafe archive member path")
        key = unicodedata.normalize("NFC", path.as_posix()).casefold()
        if key in seen:
            raise ValueError("duplicate normalized archive member path")
        seen.add(key)
        entries.append(info)
    return entries


def _normalize_identity(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", unicodedata.normalize("NFKC", value)).casefold()
    return "".join(
        character
        for character in normalized.strip()
        if not unicodedata.combining(character)
        and (character.isalnum() or "\u3400" <= character <= "\u9fff")
    )


def _parse_name(member_name: str) -> dict[str, object]:
    tokens = PurePosixPath(member_name).stem.split("_")
    if len(tokens) < 3:
        raise ValueError("new CCS filename lacks grade/area fields")
    try:
        embedded_wtw = float(tokens[0])
        grade = int(tokens[-2])
        area = float(tokens[-1])
    except ValueError as exc:
        raise ValueError("new CCS filename has invalid numeric fields") from exc
    if not 8.0 <= embedded_wtw <= 15.0 or grade not in range(4) or area < 0:
        raise ValueError("new CCS filename has implausible label fields")
    eye = next((token.upper() for token in tokens if token.upper() in {"OD", "OS"}), None)
    removable = {
        token
        for token in tokens
        if token.upper() in {"OD", "OS", "P", "N", "NA"}
        or re.fullmatch(r"20\d{6}|\d+(?:\.\d+)?", token)
    }
    identity_tokens = [
        _normalize_identity(token)
        for token in tokens
        if token not in removable and _normalize_identity(token)
    ]
    if not identity_tokens:
        raise ValueError("new CCS filename lacks a private grouping key")
    return {
        "embedded_wtw_mm_candidate": embedded_wtw,
        "grade": grade,
        "area_mm2": area,
        "eye": eye or "unknown",
        "raw_identity_hint": identity_tokens[0],
    }


def _pseudo(secret: bytes, namespace: str, raw: str, prefix: str) -> str:
    digest = hmac.new(secret, f"{namespace}\0{raw}".encode(), hashlib.sha256).hexdigest()
    return f"{prefix}-{digest[:24]}"


def _decoded_digest(data: bytes) -> str:
    with Image.open(io.BytesIO(data)) as image:
        oriented = ImageOps.exif_transpose(image).convert("RGB")
        digest = hashlib.sha256()
        digest.update(f"{oriented.width}x{oriented.height}:RGB\0".encode())
        digest.update(oriented.tobytes())
        return digest.hexdigest()


def _atomic_copy(stream: object, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    destination.parent.chmod(0o700)
    descriptor, temporary_name = tempfile.mkstemp(prefix=".image-", dir=destination.parent)
    try:
        with os.fdopen(descriptor, "wb") as output:
            shutil.copyfileobj(stream, output)
        os.replace(temporary_name, destination)
        destination.chmod(0o600)
    finally:
        Path(temporary_name).unlink(missing_ok=True)


def integrate(base_archive: Path, new_archive: Path, output_root: Path) -> dict[str, object]:
    output_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    output_root.chmod(0o700)
    with ZipFile(base_archive) as base:
        combined_v2 = _jsonl(base.read(BASE_MANIFEST))
        development_v2_bytes = base.read(BASE_DEVELOPMENT)
        test_lock_v2_bytes = base.read(BASE_TEST_LOCK)
        secret = base.read(BASE_SECRET).strip()
        if len(secret) < 32:
            raise ValueError("base pseudonymization secret is invalid")

        existing_hashes = {str(row["content_sha256"]) for row in combined_v2}
        existing_patients: dict[str, set[str]] = {}
        for row in combined_v2:
            existing_patients.setdefault(str(row["patient_group_id"]), set()).add(str(row["split"]))

        for row in combined_v2:
            relative = str(row["local_image_path"]).replace("\\", "/").lstrip("./")
            member = BASE_PREFIX + relative
            if member not in base.namelist():
                raise FileNotFoundError("a v2 manifest image is absent from the base archive")
            destination = output_root / relative
            if not destination.exists():
                with base.open(member) as source:
                    _atomic_copy(source, destination)

    new_rows: list[dict[str, object]] = []
    private_rows: list[dict[str, object]] = []
    decoded_seen: set[str] = set()
    split_counts: Counter[str] = Counter()
    with ZipFile(new_archive) as incoming:
        for info in _safe_image_entries(incoming):
            data = incoming.read(info)
            content_sha = hashlib.sha256(data).hexdigest()
            if content_sha in existing_hashes:
                raise ValueError("new CCS archive contains an exact v2 duplicate")
            decoded_sha = _decoded_digest(data)
            if decoded_sha in decoded_seen:
                raise ValueError("new CCS archive contains duplicate decoded pixels")
            decoded_seen.add(decoded_sha)
            parsed = _parse_name(info.filename)
            patient_id = _pseudo(
                secret, "delivery-patient", str(parsed["raw_identity_hint"]), "patient"
            )
            existing_splits = existing_patients.get(patient_id, set())
            if "test" in existing_splits:
                split = "unassigned"
            elif len(existing_splits) == 1:
                split = next(iter(existing_splits))
            elif existing_splits:
                raise ValueError("existing patient group crosses frozen splits")
            else:
                split = "train"
            eye_group_id = _pseudo(
                secret, "delivery-eye", f"{patient_id}\0{parsed['eye']}", "eye"
            )
            sample_id = _pseudo(
                secret, "delivery-member", f"{SOURCE_ID}\0{info.filename}", "sample"
            )
            suffix = PurePosixPath(info.filename).suffix.lower()
            relative = f"data/unfolded/current_delivery_v3/images/{content_sha}{suffix}"
            destination = output_root / relative
            if not destination.exists():
                destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                destination.write_bytes(data)
                destination.chmod(0o600)
            new_rows.append(
                {
                    "schema_version": "ccs-pco-v2.manifest.v1",
                    "sample_id": sample_id,
                    "patient_group_id": patient_id,
                    "eye_group_id": eye_group_id,
                    "content_sha256": content_sha,
                    "local_image_path": relative,
                    "source_id": SOURCE_ID,
                    "task": "CCS",
                    "split": split,
                    "legacy_split": None,
                    "quality_label": None,
                    "ccs_grade": parsed["grade"],
                    "opening_area_mm2": parsed["area_mm2"],
                    "wtw_mm": 11.3,
                    "wtw_source": "protocol_default",
                }
            )
            private_rows.append(
                {
                    "source_id": SOURCE_ID,
                    "archive_member_name": info.filename,
                    "sample_id": sample_id,
                    "content_sha256": content_sha,
                    "decoded_pixel_sha256": decoded_sha,
                    "raw_identity_hint": parsed["raw_identity_hint"],
                    "embedded_wtw_mm_candidate": parsed["embedded_wtw_mm_candidate"],
                    "label_provenance": "filename_candidate_not_clinician_adjudicated",
                }
            )
            split_counts[split] += 1

    combined_v3 = combined_v2 + new_rows
    development_v3 = [row for row in combined_v3 if row["split"] in {"train", "val"}]
    processed = output_root / "data/processed/current_delivery_v3"
    _write_jsonl(processed / "ccs_grade_area_manifest.v3.jsonl", combined_v3)
    _write_jsonl(processed / "ccs_grade_area_development_manifest.v3.jsonl", development_v3)
    private = output_root / "data/private/current_delivery_v3"
    _write_jsonl(private / "ccs_new_source_ledger.v3.jsonl", private_rows)

    v2_processed = output_root / "data/processed/current_delivery_v2"
    v2_processed.mkdir(parents=True, exist_ok=True, mode=0o700)
    (v2_processed / "legacy_overlap_development_manifest.v2.jsonl").write_bytes(
        development_v2_bytes
    )
    (v2_processed / "legacy_overlap_test_lock_manifest.v2.jsonl").write_bytes(
        test_lock_v2_bytes
    )
    for path in v2_processed.iterdir():
        path.chmod(0o600)

    report = {
        "schema_version": "ccs.dataset-integration.v3",
        "status": "complete",
        "base_records": len(combined_v2),
        "new_records": len(new_rows),
        "combined_records": len(combined_v3),
        "development_records": len(development_v3),
        "new_split_counts": dict(sorted(split_counts.items())),
        "new_grade_counts": dict(sorted(Counter(int(row["ccs_grade"]) for row in new_rows).items())),
        "exact_content_duplicates_with_v2": 0,
        "internal_new_decoded_duplicates": 0,
        "historical_test_lock_modified": False,
        "new_label_provenance": "filename_candidate_not_clinician_adjudicated",
        "new_wtw_policy": "protocol_default_11.3; embedded candidates retained privately for review",
    }
    report_path = processed / "integration_report.v3.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report_path.chmod(0o600)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-archive", type=Path, required=True)
    parser.add_argument("--new-archive", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    report = integrate(args.base_archive.resolve(), args.new_archive.resolve(), args.output_root.resolve())
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
