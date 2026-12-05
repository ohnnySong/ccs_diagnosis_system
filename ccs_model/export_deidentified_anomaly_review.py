#!/usr/bin/env python3
"""Export a de-identified review copy of the anomalous validation group."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image, ImageDraw, ImageOps


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--output-zip", type=Path, required=True)
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in args.manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    validation = [row for row in rows if row.get("split") == "val"]
    group_counts = Counter(str(row["patient_group_id"]) for row in validation)
    group_id, count = group_counts.most_common(1)[0]
    selected = [row for row in validation if str(row["patient_group_id"]) == group_id]
    if count != 134 or len(selected) != 134:
        raise ValueError(f"expected anomalous group of 134 records, found {len(selected)}")

    if args.output_dir.exists():
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True, mode=0o700)
    for index, row in enumerate(selected, 1):
        source = Path(str(row["local_image_path"]))
        if not source.is_absolute():
            source = args.data_root / source
        with Image.open(source) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB")
        width, height = image.size
        # Match the established training redaction zone while preserving the eye.
        ImageDraw.Draw(image).rectangle(
            (0, 0, round(width * 0.35), round(height * 0.06)), fill=(0, 0, 0)
        )
        destination = args.output_dir / f"验证集134异常_{index:03d}.jpg"
        image.save(destination, format="JPEG", quality=95, optimize=True, exif=b"")

    readme = (
        "验证集134异常\n"
        "\n"
        "共134张去标识化审核图像。\n"
        "处理：顺序重命名、移除EXIF、遮盖左上角信息区。\n"
        "未包含患者姓名、患者编号、患者分组ID、原始文件名或原始路径。\n"
    )
    (args.output_dir / "README.txt").write_text(readme, encoding="utf-8")
    args.output_zip.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.output_zip, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(args.output_dir.iterdir()):
            archive.write(path, arcname=f"验证集134异常/{path.name}")
    print(json.dumps({"images": len(selected), "zip": str(args.output_zip)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
