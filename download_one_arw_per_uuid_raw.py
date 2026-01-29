"""
Download one raw image from each UUID folder's raw/ subfolder in an S3 bucket.

This script uses the AWS CLI (already configured on your machine) to:
- list top-level UUID prefixes (or under a provided base prefix)
- for each UUID, find the first raw image (ignoring .png, .jpg, .jpeg, .tpeg) inside UUID/raw/
- download that file to a local output directory, organized by UUID

Example:
  python download_one_arw_per_uuid_raw.py --bucket image-upload-autohdr-j
  python download_one_arw_per_uuid_raw.py --bucket image-upload-autohdr-j --output-dir raw
  python download_one_arw_per_uuid_raw.py --bucket image-upload-autohdr-j --only-uuid 00049f6d-e19b-47a9-bf5e-caec875e2ced

PowerShell note:
  If you do want to pass an empty base prefix explicitly, prefer single quotes:
    --base-prefix ''
"""

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from datetime import datetime, timezone
from typing import Any, Iterable, Optional


@dataclass(frozen=True)
class S3Object:
    key: str
    size_bytes: int


def _run_aws_json(args: list[str]) -> dict[str, Any]:
    try:
        result = subprocess.run(
            args,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError as e:
        raise FileNotFoundError(
            "AWS CLI not found. Ensure `aws` is installed and on PATH."
        ) from e

    if result.returncode != 0:
        stderr = result.stderr.strip()
        stdout = result.stdout.strip()
        raise RuntimeError(
            "AWS CLI command failed.\n"
            f"Command: {' '.join(args)}\n"
            f"STDERR: {stderr}\n"
            f"STDOUT: {stdout}"
        )

    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as e:
        raise ValueError(
            "Failed to parse AWS CLI JSON output.\n"
            f"Command: {' '.join(args)}\n"
            f"Output: {result.stdout[:2000]}"
        ) from e


def _normalize_prefix(prefix: str) -> str:
    if prefix == "":
        return ""
    if prefix.endswith("/"):
        return prefix
    return f"{prefix}/"


def _iter_common_prefixes(bucket: str, prefix: str) -> Iterable[str]:
    continuation_token: Optional[str] = None

    while True:
        cmd: list[str] = [
            "aws",
            "s3api",
            "list-objects-v2",
            "--bucket",
            bucket,
            "--prefix",
            prefix,
            "--delimiter",
            "/",
            "--output",
            "json",
        ]
        if continuation_token is not None:
            cmd.extend(["--continuation-token", continuation_token])

        data = _run_aws_json(cmd)
        for item in data.get("CommonPrefixes", []):
            p = item.get("Prefix")
            if isinstance(p, str) and p != "":
                yield p

        is_truncated = data.get("IsTruncated")
        if is_truncated is True:
            next_token = data.get("NextContinuationToken")
            if not isinstance(next_token, str) or next_token == "":
                raise RuntimeError(
                    "S3 list-objects-v2 response is truncated but missing NextContinuationToken."
                )
            continuation_token = next_token
            continue

        break


def _is_ignored_extension(key: str) -> bool:
    """Check if file extension should be ignored (not considered a raw image)."""
    ignored_extensions = {".png", ".jpg", ".jpeg", ".tpeg"}
    key_lower = key.lower()
    for ext in ignored_extensions:
        if key_lower.endswith(ext):
            return True
    return False


def _find_first_raw_image_object(bucket: str, raw_prefix: str) -> Optional[S3Object]:
    """Find the first raw image object (ignoring .png, .jpg, .jpeg, .tpeg)."""
    continuation_token: Optional[str] = None

    while True:
        cmd: list[str] = [
            "aws",
            "s3api",
            "list-objects-v2",
            "--bucket",
            bucket,
            "--prefix",
            raw_prefix,
            "--max-keys",
            "1000",
            "--output",
            "json",
        ]
        if continuation_token is not None:
            cmd.extend(["--continuation-token", continuation_token])

        data = _run_aws_json(cmd)
        contents = data.get("Contents", [])
        if not isinstance(contents, list):
            raise TypeError("Unexpected S3 response: Contents is not a list.")

        for obj in contents:
            if not isinstance(obj, dict):
                continue
            key = obj.get("Key")
            size = obj.get("Size")
            if not isinstance(key, str) or key == "":
                continue
            # Skip ignored extensions (.png, .jpg, .jpeg, .tpeg)
            if _is_ignored_extension(key):
                continue
            if not isinstance(size, int):
                size = 0
            return S3Object(key=key, size_bytes=size)

        is_truncated = data.get("IsTruncated")
        if is_truncated is True:
            next_token = data.get("NextContinuationToken")
            if not isinstance(next_token, str) or next_token == "":
                raise RuntimeError(
                    "S3 list-objects-v2 response is truncated but missing NextContinuationToken."
                )
            continuation_token = next_token
            continue

        return None


def _list_some_object_keys(bucket: str, prefix: str, max_keys: int) -> list[str]:
    if max_keys <= 0:
        raise ValueError("max_keys must be > 0")

    data = _run_aws_json(
        [
            "aws",
            "s3api",
            "list-objects-v2",
            "--bucket",
            bucket,
            "--prefix",
            prefix,
            "--max-keys",
            str(max_keys),
            "--output",
            "json",
        ]
    )
    contents = data.get("Contents", [])
    if contents is None:
        return []
    if not isinstance(contents, list):
        raise TypeError("Unexpected S3 response: Contents is not a list.")

    keys: list[str] = []
    for obj in contents:
        if not isinstance(obj, dict):
            continue
        key = obj.get("Key")
        if isinstance(key, str) and key != "":
            keys.append(key)
    return keys


def _download_s3_object(bucket: str, key: str, local_path: Path) -> None:
    local_path.parent.mkdir(parents=True, exist_ok=True)

    result = subprocess.run(
        ["aws", "s3", "cp", f"s3://{bucket}/{key}", str(local_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            "Failed to download S3 object.\n"
            f"S3: s3://{bucket}/{key}\n"
            f"Local: {local_path}\n"
            f"STDERR: {result.stderr.strip()}\n"
            f"STDOUT: {result.stdout.strip()}"
        )


def _processed_marker_path(output_dir: Path, uuid: str) -> Path:
    return output_dir / ".processed" / f"{uuid}.json"


def _has_been_processed(output_dir: Path, uuid: str) -> bool:
    return _processed_marker_path(output_dir=output_dir, uuid=uuid).exists()


def _write_processed_marker(
    output_dir: Path,
    uuid: str,
    status: str,
    s3_prefix: str,
    selected_key: Optional[str],
) -> None:
    marker_path = _processed_marker_path(output_dir=output_dir, uuid=uuid)
    marker_path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "uuid": uuid,
        "status": status,
        "s3_prefix": s3_prefix,
        "selected_key": selected_key,
        "written_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    marker_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _uuid_from_prefix(base_prefix: str, full_prefix: str) -> str:
    if not full_prefix.startswith(base_prefix):
        raise ValueError(
            f"Prefix mismatch. base_prefix={base_prefix!r} full_prefix={full_prefix!r}"
        )
    remainder = full_prefix[len(base_prefix) :]
    remainder = remainder.strip("/")
    if remainder == "":
        raise ValueError(f"Could not extract UUID from prefix: {full_prefix!r}")
    # Only take the first path segment
    return remainder.split("/", 1)[0]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download one raw image from each UUID/raw/ folder in an S3 bucket (using AWS CLI). Ignores .png, .jpg, .jpeg, .tpeg."
    )
    parser.add_argument("--bucket", required=True, help="S3 bucket name")
    parser.add_argument(
        "--base-prefix",
        required=False,
        default="",
        help='Prefix under which UUID folders exist (default: "" for bucket root)',
    )
    parser.add_argument(
        "--output-dir",
        required=False,
        default="raw",
        help="Local output directory to write downloads into (default: raw)",
    )
    parser.add_argument(
        "--only-uuid",
        required=False,
        default=None,
        help="If provided, only process this single UUID (for testing).",
    )

    args = parser.parse_args()
    bucket: str = args.bucket
    base_prefix: str = _normalize_prefix(args.base_prefix)
    output_dir: Path = Path(args.output_dir)
    only_uuid: Optional[str] = args.only_uuid

    output_dir.mkdir(parents=True, exist_ok=True)

    if only_uuid is not None:
        normalized_uuid = only_uuid.strip().strip("/")
        if normalized_uuid == "":
            raise ValueError("--only-uuid was provided but empty after normalization.")
        uuid_prefixes = [f"{base_prefix}{normalized_uuid}/"]
        print(f"Testing single UUID under s3://{bucket}/{base_prefix}: {normalized_uuid}")
    else:
        uuid_prefixes = list(_iter_common_prefixes(bucket=bucket, prefix=base_prefix))
        if len(uuid_prefixes) == 0:
            raise RuntimeError(
                f"No UUID prefixes found under s3://{bucket}/{base_prefix} (check --base-prefix)."
            )
        print(f"Found {len(uuid_prefixes)} UUID folders under s3://{bucket}/{base_prefix}")

    downloaded = 0
    skipped = 0
    skipped_already_processed = 0
    missing_raw_or_arw = 0
    failed = 0

    for idx, full_prefix in enumerate(sorted(uuid_prefixes), start=1):
        uuid = _uuid_from_prefix(base_prefix=base_prefix, full_prefix=full_prefix)
        raw_prefix = f"{base_prefix}{uuid}/raw/"

        if _has_been_processed(output_dir=output_dir, uuid=uuid):
            skipped_already_processed += 1
            print(f"[{idx}/{len(uuid_prefixes)}] {uuid}: already processed, skipping")
            continue

        try:
            raw_image_obj = _find_first_raw_image_object(
                bucket=bucket,
                raw_prefix=raw_prefix,
            )
        except Exception as e:
            failed += 1
            print(
                f"[{idx}/{len(uuid_prefixes)}] {uuid}: ERROR listing raw images under {raw_prefix}: {e}"
            )
            _write_processed_marker(
                output_dir=output_dir,
                uuid=uuid,
                status="list_failed",
                s3_prefix=raw_prefix,
                selected_key=None,
            )
            continue
        if raw_image_obj is None:
            missing_raw_or_arw += 1
            try:
                sample_keys = _list_some_object_keys(
                    bucket=bucket, prefix=raw_prefix, max_keys=10
                )
            except Exception as e:
                sample_keys = []
                print(
                    f"[{idx}/{len(uuid_prefixes)}] {uuid}: no raw image found under {raw_prefix} (also failed to list sample keys: {e})"
                )
                _write_processed_marker(
                    output_dir=output_dir,
                    uuid=uuid,
                    status="list_failed",
                    s3_prefix=raw_prefix,
                    selected_key=None,
                )
                continue

            if len(sample_keys) == 0:
                print(
                    f"[{idx}/{len(uuid_prefixes)}] {uuid}: no objects found under {raw_prefix}"
                )
                _write_processed_marker(
                    output_dir=output_dir,
                    uuid=uuid,
                    status="no_objects",
                    s3_prefix=raw_prefix,
                    selected_key=None,
                )
            else:
                print(
                    f"[{idx}/{len(uuid_prefixes)}] {uuid}: objects exist under {raw_prefix} but all are ignored (.png/.jpg/.jpeg/.tpeg) or no raw images found"
                )
                for k in sample_keys:
                    print(f"  - {k}")
                _write_processed_marker(
                    output_dir=output_dir,
                    uuid=uuid,
                    status="no_raw_images",
                    s3_prefix=raw_prefix,
                    selected_key=None,
                )
            continue

        filename = Path(raw_image_obj.key).name
        local_path = output_dir / uuid / filename

        if local_path.exists():
            skipped += 1
            print(f"[{idx}/{len(uuid_prefixes)}] {uuid}: exists, skipping {filename}")
            _write_processed_marker(
                output_dir=output_dir,
                uuid=uuid,
                status="already_downloaded",
                s3_prefix=raw_prefix,
                selected_key=raw_image_obj.key,
            )
            continue

        print(f"[{idx}/{len(uuid_prefixes)}] {uuid}: downloading {filename} ({raw_image_obj.size_bytes} bytes)")
        try:
            _download_s3_object(bucket=bucket, key=raw_image_obj.key, local_path=local_path)
            downloaded += 1
            _write_processed_marker(
                output_dir=output_dir,
                uuid=uuid,
                status="downloaded",
                s3_prefix=raw_prefix,
                selected_key=raw_image_obj.key,
            )
        except Exception as e:
            failed += 1
            print(f"[{idx}/{len(uuid_prefixes)}] {uuid}: ERROR {e}")
            _write_processed_marker(
                output_dir=output_dir,
                uuid=uuid,
                status="download_failed",
                s3_prefix=raw_prefix,
                selected_key=raw_image_obj.key,
            )

    print("\n" + "=" * 60)
    print("Done.")
    print(f"Downloaded: {downloaded}")
    print(f"Skipped (already existed): {skipped}")
    print(f"Skipped (already processed): {skipped_already_processed}")
    print(f"No raw images found: {missing_raw_or_arw}")
    print(f"Failed: {failed}")


if __name__ == "__main__":
    main()

