"""Resilient, idempotent dataset acquisition and verification CLI for LFO-Eraser.

Self-contained script (no ``src`` imports) reading configuration from
``configs/defaults.yaml``. Supports ``--tabular``, ``--vision``, ``--urbancars``,
``--all``, ``--dataset``, ``--config``, ``--force``, ``--keep-archives``, and
``--generate-urbancars``.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import time
from typing import Any
import zipfile

from huggingface_hub import get_token as hf_get_token
from huggingface_hub import hf_hub_url
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from scipy.io import arff
from sklearn.datasets import fetch_openml
from urllib3.util.retry import Retry
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "defaults.yaml"
REQUEST_TIMEOUT: tuple[int, int] = (15, 120)
HTML_SIGNATURES: tuple[bytes, ...] = (b"<!doctype", b"<html", b"<head", b"<?xml")
DATASET_ORDER: tuple[str, ...] = (
    "compas",
    "lsac",
    "adult",
    "utkface",
    "celeba",
    "urbancars",
)
OPENML_ADULT_COLUMNS: list[str] = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education-num",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
    "native-country",
    "class",
]

MIN_FREE_BYTES_UTKFACE = int(0.5 * (1024**3))
MIN_FREE_BYTES_CELEBA = int(4.0 * (1024**3))
MIN_FREE_BYTES_CELEBA_PARQUET = int(12.0 * (1024**3))
MIN_FREE_BYTES_URBANCARS_GEN = int(50.0 * (1024**3))


class DownloadIntegrityError(RuntimeError):
    """Raised when a downloaded payload fails HTML, magic-byte, or size checks."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    print(f"[{utc_now_iso()}] {msg}", flush=True)


def resolve_path(rel_or_abs: str | Path) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def rel_to_root(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def file_record(path: Path, include_sha256: bool = True) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "path": rel_to_root(path),
        "size_bytes": path.stat().st_size,
    }
    if include_sha256:
        rec["sha256"] = compute_sha256(path)
    return rec


def build_http_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=4,
        backoff_factor=1.5,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["HEAD", "GET"],
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    ca_bundle = (
        os.environ.get("REQUESTS_CA_BUNDLE")
        or os.environ.get("CURL_CA_BUNDLE")
        or os.environ.get("SSL_CERT_FILE")
    )
    if ca_bundle:
        session.verify = ca_bundle
    return session


def has_kaggle_credentials() -> bool:
    if (Path.home() / ".kaggle" / "kaggle.json").is_file():
        return True
    if os.environ.get("KAGGLE_API_TOKEN"):
        return True
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True
    return False


def has_hf_token() -> bool:
    if os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"):
        return True
    try:
        return bool(hf_get_token())
    except Exception:
        return False


def validate_magic_and_not_html(
    first_bytes: bytes,
    expected_kind: str,
    url: str,
) -> None:
    if not first_bytes:
        raise DownloadIntegrityError(f"Empty response payload from {url}")
    head_stripped = first_bytes.lstrip()[:64].lower()
    for sig in HTML_SIGNATURES:
        if head_stripped.startswith(sig):
            raise DownloadIntegrityError(
                f"Rejected HTML/XML error payload from {url} (starts with {sig!r})"
            )
    if expected_kind == "zip":
        if len(first_bytes) < 4 or first_bytes[:4] not in (
            b"PK\x03\x04",
            b"PK\x05\x06",
        ):
            raise DownloadIntegrityError(
                f"Invalid ZIP magic bytes from {url}: {first_bytes[:8]!r}"
            )
    elif expected_kind == "tar.gz":
        if len(first_bytes) < 2 or first_bytes[:2] != b"\x1f\x8b":
            raise DownloadIntegrityError(
                f"Invalid gzip/tar.gz magic bytes from {url}: {first_bytes[:8]!r}"
            )


def stream_download_to_path(
    session: requests.Session,
    url: str,
    dest_path: Path,
    staging_dir: Path,
    expected_kind: str = "text",
    headers: dict[str, str] | None = None,
) -> Path:
    """Download ``url`` atomically via ``staging_dir/*.part`` with HTML & magic checks."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    staging_dir.mkdir(parents=True, exist_ok=True)
    part_path = staging_dir / f"{dest_path.name}.{os.getpid()}.part"
    chunk_size = 1024 * 1024 if expected_kind in ("zip", "tar.gz") else 65536

    try:
        with session.get(
            url,
            stream=True,
            timeout=REQUEST_TIMEOUT,
            allow_redirects=True,
            headers=headers or {},
        ) as resp:
            resp.raise_for_status()
            content_type = resp.headers.get("Content-Type", "").lower()
            if "text/html" in content_type or "application/xhtml" in content_type:
                raise DownloadIntegrityError(
                    f"Rejected HTML Content-Type ({content_type}) from {url}"
                )

            content_length_raw = resp.headers.get("Content-Length")
            content_encoding = resp.headers.get("Content-Encoding", "").strip()
            expected_len = (
                int(content_length_raw)
                if content_length_raw and content_length_raw.isdigit() and not content_encoding
                else None
            )

            written = 0
            first_bytes = b""
            last_report = time.monotonic()

            with part_path.open("wb") as f:
                for chunk in resp.iter_content(chunk_size=chunk_size):
                    if not chunk:
                        continue
                    if len(first_bytes) < 512:
                        needed = 512 - len(first_bytes)
                        first_bytes += chunk[:needed]
                        if written == 0:
                            validate_magic_and_not_html(first_bytes, expected_kind, url)
                    f.write(chunk)
                    written += len(chunk)

                    now = time.monotonic()
                    if expected_len and expected_len >= 10_000_000 and (now - last_report) >= 10.0:
                        pct = (written / expected_len) * 100.0
                        log(
                            f"  streaming {dest_path.name}: "
                            f"{written / (1024**2):.1f} / {expected_len / (1024**2):.1f} MiB ({pct:.1f}%)"
                        )
                        last_report = now

                if written == 0:
                    raise DownloadIntegrityError(f"Downloaded 0 bytes from {url}")
                validate_magic_and_not_html(first_bytes, expected_kind, url)
                f.flush()
                os.fsync(f.fileno())

            if expected_len is not None and written != expected_len:
                raise DownloadIntegrityError(
                    f"Size mismatch for {url}: expected {expected_len} bytes, got {written}"
                )

        os.replace(part_path, dest_path)
        return dest_path
    except Exception:
        if part_path.exists():
            part_path.unlink(missing_ok=True)
        raise


def stream_hf_file(
    session: requests.Session,
    repo_id: str,
    filename: str,
    dest_path: Path,
    staging_dir: Path,
    expected_kind: str = "text",
) -> tuple[Path, str]:
    """Stream a Hugging Face dataset file directly without ~/.cache duplication."""
    url = hf_hub_url(repo_id=repo_id, filename=filename, repo_type="dataset")
    try:
        stream_download_to_path(
            session=session,
            url=url,
            dest_path=dest_path,
            staging_dir=staging_dir,
            expected_kind=expected_kind,
        )
        return dest_path, url
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else None
        if status in (401, 403):
            token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
            if not token:
                try:
                    token = hf_get_token()
                except Exception:
                    token = None
            if token:
                log(f"  retrying {repo_id}/{filename} with Hugging Face token after HTTP {status}")
                stream_download_to_path(
                    session=session,
                    url=url,
                    dest_path=dest_path,
                    staging_dir=staging_dir,
                    expected_kind=expected_kind,
                    headers={"Authorization": f"Bearer {token}"},
                )
                return dest_path, url
        raise


def check_local_file_not_html(path: Path) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise DownloadIntegrityError(f"Missing or empty file: {path}")
    with path.open("rb") as f:
        head = f.read(512)
    validate_magic_and_not_html(head, expected_kind="text", url=str(path))


def load_metadata(metadata_path: Path) -> dict[str, Any]:
    if metadata_path.is_file():
        try:
            with metadata_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and isinstance(data.get("datasets"), dict):
                return data
        except Exception:
            pass
    return {
        "schema_version": "1.0",
        "updated_at_utc": utc_now_iso(),
        "environment": {},
        "datasets": {},
    }


def save_metadata(metadata_path: Path, data: dict[str, Any], raw_root: Path) -> None:
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    data["schema_version"] = "1.0"
    data["updated_at_utc"] = utc_now_iso()
    data["environment"] = {
        "python": sys.version.split()[0],
        "os": os.name,
        "platform": sys.platform,
        "kaggle_credentials_present": has_kaggle_credentials(),
        "hf_token_present": has_hf_token(),
        "free_disk_bytes_after": shutil.disk_usage(raw_root).free,
    }
    tmp_path = metadata_path.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=False)
        f.write("\n")
    os.replace(tmp_path, metadata_path)


# ---------------------------------------------------------------------------
# COMPAS
# ---------------------------------------------------------------------------


def verify_compas(raw_file: Path, cfg: dict[str, Any], allow_prefiltered: bool = False) -> dict[str, Any]:
    check_local_file_not_html(raw_file)
    df = pd.read_csv(raw_file, low_memory=False)
    expected = cfg["expected_counts"]
    raw_rows = int(len(df))
    warnings: list[str] = []

    if raw_rows != expected["raw_rows"]:
        if allow_prefiltered and raw_rows == expected["filtered_total"]:
            warnings.append(
                f"Using pre-filtered fallback ({raw_rows} rows instead of raw {expected['raw_rows']})."
            )
        else:
            raise ValueError(
                f"COMPAS raw_rows mismatch: got {raw_rows}, expected {expected['raw_rows']}"
            )

    for col in ("race", "score_text", "c_charge_degree", cfg["target_col"]):
        if col not in df.columns:
            raise ValueError(f"COMPAS missing required column: {col}")

    for feat in cfg.get("default_features", []):
        if feat not in df.columns:
            raise ValueError(f"COMPAS missing default feature: {feat}")

    if not pd.api.types.is_string_dtype(df["race"]):
        raise ValueError(f"COMPAS 'race' expected string dtype, got {df['race'].dtype}")

    pf = cfg["propublica_filter"]
    mask = (
        (df["days_b_screening_arrest"] >= pf["days_b_screening_arrest_min"])
        & (df["days_b_screening_arrest"] <= pf["days_b_screening_arrest_max"])
        & (df["is_recid"] != pf["is_recid_exclude"])
        & (df["c_charge_degree"] != pf["c_charge_degree_exclude"])
        & df["score_text"].notna()
        & (df["score_text"] != pf["score_text_exclude"])
    )
    filtered = df.loc[mask]
    filtered_total = int(len(filtered))
    if filtered_total != expected["filtered_total"]:
        raise ValueError(
            f"COMPAS filtered_total mismatch: got {filtered_total}, expected {expected['filtered_total']}"
        )

    race_counts = filtered["race"].value_counts()
    aa_count = int(race_counts.get("African-American", 0))
    cau_count = int(race_counts.get("Caucasian", 0))
    primary_total = aa_count + cau_count

    if aa_count != expected["african_american"] or cau_count != expected["caucasian"]:
        raise ValueError(
            f"COMPAS primary group counts mismatch: AA={aa_count} (exp {expected['african_american']}), "
            f"Caucasian={cau_count} (exp {expected['caucasian']})"
        )
    if primary_total != expected["primary_total"]:
        raise ValueError(
            f"COMPAS primary_total mismatch: got {primary_total}, expected {expected['primary_total']}"
        )

    return {
        "passed": True,
        "counts": {
            "raw_rows": raw_rows,
            "filtered_total": filtered_total,
            "primary_total": primary_total,
            "african_american": aa_count,
            "caucasian": cau_count,
        },
        "warnings": warnings,
    }


def run_compas(
    session: requests.Session,
    cfg: dict[str, Any],
    existing_meta: dict[str, Any] | None,
    force: bool,
) -> dict[str, Any]:
    raw_dir = resolve_path(cfg["raw_dir"])
    raw_file = resolve_path(cfg["raw_file"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    staging_dir = raw_dir / ".staging"

    if not force and raw_file.is_file():
        try:
            allow_pre = bool(existing_meta and existing_meta.get("fallback_used"))
            ver = verify_compas(raw_file, cfg, allow_prefiltered=allow_pre)
            log(
                f"[compas] Already verified on disk ({ver['counts']}); skipping download."
            )
            return {
                "dataset": "compas",
                "modality": "tabular",
                "status": "verified",
                "source_type": (existing_meta or {}).get("source_type", "http"),
                "source_url": (existing_meta or {}).get("source_url", cfg["source_url"]),
                "fallback_used": bool((existing_meta or {}).get("fallback_used", False)),
                "skipped_download": True,
                "downloaded_at_utc": (existing_meta or {}).get(
                    "downloaded_at_utc", utc_now_iso()
                ),
                "files": [file_record(raw_file, include_sha256=True)],
                "verification": ver,
                "error": None,
                "manual_instructions": None,
            }
        except Exception as exc:
            log(f"[compas] Existing file failed verification ({exc}); re-downloading.")

    urls = [(cfg["source_url"], False)] + [(u, True) for u in cfg.get("fallback_urls", [])]
    last_err: Exception | None = None
    try:
        for url, is_fallback in urls:
            try:
                log(f"[compas] Downloading from {url} ...")
                stream_download_to_path(
                    session=session,
                    url=url,
                    dest_path=raw_file,
                    staging_dir=staging_dir,
                    expected_kind="text",
                )
                ver = verify_compas(raw_file, cfg, allow_prefiltered=is_fallback)
                log(f"[compas] Verified: {ver['counts']}")
                return {
                    "dataset": "compas",
                    "modality": "tabular",
                    "status": "verified",
                    "source_type": "http",
                    "source_url": url,
                    "fallback_used": is_fallback,
                    "skipped_download": False,
                    "downloaded_at_utc": utc_now_iso(),
                    "files": [file_record(raw_file, include_sha256=True)],
                    "verification": ver,
                    "error": None,
                    "manual_instructions": None,
                }
            except Exception as exc:
                last_err = exc
                log(f"[compas] Source failed ({url}): {exc}")
        raise RuntimeError(f"All COMPAS sources failed: {last_err}")
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# LSAC
# ---------------------------------------------------------------------------


def _normalize_lsac_arff(arff_path: Path, out_csv_path: Path) -> None:
    data, _meta = arff.loadarff(arff_path)
    df = pd.DataFrame(data)
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].apply(
                lambda v: v.decode("utf-8") if isinstance(v, (bytes, bytearray)) else v
            )
    if "racetxt" in df.columns and "race" not in df.columns:
        df["race"] = (
            df["racetxt"]
            .astype(str)
            .str.strip()
            .map({"1": "White", "0": "Non-White", "1.0": "White", "0.0": "Non-White"})
        )
        df = df.drop(columns=["racetxt"])
    for col in df.columns:
        if col != "race":
            df[col] = pd.to_numeric(df[col], errors="raise")
    df.to_csv(out_csv_path, index=False)


def _normalize_lsac_fallback_csv(csv_path: Path, out_csv_path: Path) -> None:
    df = pd.read_csv(csv_path)
    if "racetxt" in df.columns and "race" not in df.columns:
        df["race"] = (
            df["racetxt"]
            .astype(str)
            .str.strip()
            .map({"1": "White", "0": "Non-White", "1.0": "White", "0.0": "Non-White"})
        )
        df = df.drop(columns=["racetxt"])
    df.to_csv(out_csv_path, index=False)


def verify_lsac(
    raw_file: Path,
    cfg: dict[str, Any],
    allow_degraded_fallback: bool = False,
) -> dict[str, Any]:
    check_local_file_not_html(raw_file)
    df = pd.read_csv(raw_file)
    expected = cfg["expected_counts"]
    warnings: list[str] = []

    target_col = cfg["target_col"]
    bias_col = cfg["bias_col"]
    for col in (target_col, bias_col):
        if col not in df.columns:
            raise ValueError(f"LSAC missing required column: {col}")

    for feat in cfg.get("default_features", []):
        if feat not in df.columns:
            raise ValueError(f"LSAC missing default feature: {feat}")

    leaky_set = set(cfg.get("leaky_exclude_columns", []))
    leaky_suffix = cfg.get("leaky_exclude_suffix", "_prediction")
    leaky_in_default = [
        c for c in cfg.get("default_features", []) if c in leaky_set or c.endswith(leaky_suffix)
    ]
    leaky_in_raw = [c for c in df.columns if c in leaky_set or c.endswith(leaky_suffix)]
    if leaky_in_default or leaky_in_raw:
        raise ValueError(
            f"LSAC leaky columns detected! default={leaky_in_default}, raw={leaky_in_raw}"
        )

    if not pd.api.types.is_string_dtype(df[bias_col]):
        raise ValueError(f"LSAC '{bias_col}' expected string dtype, got {df[bias_col].dtype}")

    total_rows = int(len(df))
    race_counts = df[bias_col].value_counts()
    white_count = int(race_counts.get("White", 0))
    non_white_count = int(race_counts.get("Non-White", 0))
    degraded = False

    if total_rows != expected["total_rows"]:
        if allow_degraded_fallback and total_rows == 18692:
            degraded = True
            warnings.append(
                "degraded_fallback_row_count: fallback source has 18,692 rows (2,106 Non-White rows absent)."
            )
        else:
            raise ValueError(
                f"LSAC row count mismatch: got {total_rows}, expected {expected['total_rows']}"
            )
    else:
        if white_count != expected["white"] or non_white_count != expected["non_white"]:
            raise ValueError(
                f"LSAC race counts mismatch: White={white_count} (exp {expected['white']}), "
                f"Non-White={non_white_count} (exp {expected['non_white']})"
            )

    pass_vals = set(pd.to_numeric(df[target_col], errors="raise").dropna().unique().tolist())
    if not pass_vals.issubset({0, 1, 0.0, 1.0}) or len(pass_vals) < 2:
        raise ValueError(f"LSAC '{target_col}' unexpected values: {sorted(pass_vals)}")

    return {
        "passed": True,
        "degraded_fallback_row_count": degraded,
        "counts": {
            "total_rows": total_rows,
            "white": white_count,
            "non_white": non_white_count,
            "leaky_columns_count": 0,
        },
        "warnings": warnings,
    }


def run_lsac(
    session: requests.Session,
    cfg: dict[str, Any],
    existing_meta: dict[str, Any] | None,
    force: bool,
) -> dict[str, Any]:
    raw_dir = resolve_path(cfg["raw_dir"])
    raw_file = resolve_path(cfg["raw_file"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    staging_dir = raw_dir / ".staging"

    if not force and raw_file.is_file():
        try:
            allow_deg = bool(existing_meta and existing_meta.get("fallback_used"))
            ver = verify_lsac(raw_file, cfg, allow_degraded_fallback=allow_deg)
            log(f"[lsac] Already verified on disk ({ver['counts']}); skipping download.")
            return {
                "dataset": "lsac",
                "modality": "tabular",
                "status": "verified",
                "source_type": (existing_meta or {}).get("source_type", "http"),
                "source_url": (existing_meta or {}).get("source_url", cfg["source_url"]),
                "fallback_used": bool((existing_meta or {}).get("fallback_used", False)),
                "skipped_download": True,
                "downloaded_at_utc": (existing_meta or {}).get(
                    "downloaded_at_utc", utc_now_iso()
                ),
                "files": [file_record(raw_file, include_sha256=True)],
                "verification": ver,
                "error": None,
                "manual_instructions": None,
            }
        except Exception as exc:
            log(f"[lsac] Existing file failed verification ({exc}); re-downloading.")

    urls = [(cfg["source_url"], False)] + [(u, True) for u in cfg.get("fallback_urls", [])]
    last_err: Exception | None = None
    try:
        for url, is_fallback in urls:
            try:
                log(f"[lsac] Downloading from {url} ...")
                if not is_fallback:
                    stream_download_to_path(
                        session=session,
                        url=url,
                        dest_path=raw_file,
                        staging_dir=staging_dir,
                        expected_kind="text",
                    )
                else:
                    staging_dir.mkdir(parents=True, exist_ok=True)
                    fb_name = Path(url.split("?")[0]).name or "lsac_fallback.dat"
                    fb_local = staging_dir / fb_name
                    stream_download_to_path(
                        session=session,
                        url=url,
                        dest_path=fb_local,
                        staging_dir=staging_dir,
                        expected_kind="text",
                    )
                    tmp_norm = staging_dir / "law_school_clean.norm.csv"
                    if fb_local.suffix.lower() == ".arff":
                        _normalize_lsac_arff(fb_local, tmp_norm)
                    else:
                        _normalize_lsac_fallback_csv(fb_local, tmp_norm)
                    os.replace(tmp_norm, raw_file)

                ver = verify_lsac(raw_file, cfg, allow_degraded_fallback=is_fallback)
                log(f"[lsac] Verified: {ver['counts']}")
                return {
                    "dataset": "lsac",
                    "modality": "tabular",
                    "status": "verified",
                    "source_type": "http",
                    "source_url": url,
                    "fallback_used": is_fallback,
                    "skipped_download": False,
                    "downloaded_at_utc": utc_now_iso(),
                    "files": [file_record(raw_file, include_sha256=True)],
                    "verification": ver,
                    "error": None,
                    "manual_instructions": None,
                }
            except Exception as exc:
                last_err = exc
                log(f"[lsac] Source failed ({url}): {exc}")
        raise RuntimeError(f"All LSAC sources failed: {last_err}")
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Adult Census
# ---------------------------------------------------------------------------


def verify_adult(raw_file: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    check_local_file_not_html(raw_file)
    df = pd.read_csv(raw_file)
    expected = cfg["expected_counts"]
    total_rows = int(len(df))
    if total_rows != expected["total_rows"]:
        raise ValueError(
            f"Adult row count mismatch: got {total_rows}, expected {expected['total_rows']}"
        )

    target_col = cfg["target_col"]
    for col in [target_col, *cfg["bias_cols"]]:
        if col not in df.columns:
            raise ValueError(f"Adult missing required column: {col}")
        if df[col].isna().any():
            raise ValueError(f"Adult column '{col}' contains unexpected nulls")
        if not pd.api.types.is_string_dtype(df[col]):
            raise ValueError(f"Adult column '{col}' expected string dtype, got {df[col].dtype}")

    class_counts = df[target_col].value_counts().to_dict()
    if set(class_counts.keys()) != {"<=50K", ">50K"}:
        raise ValueError(f"Adult unexpected '{target_col}' classes: {class_counts}")

    sex_counts = df["sex"].value_counts().to_dict()
    if set(sex_counts.keys()) != {"Male", "Female"}:
        raise ValueError(f"Adult unexpected 'sex' values: {sex_counts}")

    race_counts = df["race"].value_counts().to_dict()
    if "White" not in race_counts or len(race_counts) < 2:
        raise ValueError(f"Adult unexpected 'race' values: {race_counts}")

    return {
        "passed": True,
        "counts": {
            "total_rows": total_rows,
            "sex": {str(k): int(v) for k, v in sex_counts.items()},
            "race": {str(k): int(v) for k, v in race_counts.items()},
            "class": {str(k): int(v) for k, v in class_counts.items()},
        },
        "warnings": [],
    }


def run_adult(
    session: requests.Session,
    cfg: dict[str, Any],
    existing_meta: dict[str, Any] | None,
    force: bool,
) -> dict[str, Any]:
    raw_dir = resolve_path(cfg["raw_dir"])
    raw_file = resolve_path(cfg["raw_file"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    staging_dir = raw_dir / ".staging"

    if not force and raw_file.is_file():
        try:
            ver = verify_adult(raw_file, cfg)
            log(
                f"[adult] Already verified on disk (rows={ver['counts']['total_rows']}); skipping download."
            )
            return {
                "dataset": "adult",
                "modality": "tabular",
                "status": "verified",
                "source_type": (existing_meta or {}).get("source_type", "openml"),
                "source_url": (existing_meta or {}).get(
                    "source_url",
                    f"openml://{cfg['openml']['name']}/v{cfg['openml']['version']}/id={cfg['openml']['data_id']}",
                ),
                "fallback_used": bool((existing_meta or {}).get("fallback_used", False)),
                "skipped_download": True,
                "downloaded_at_utc": (existing_meta or {}).get(
                    "downloaded_at_utc", utc_now_iso()
                ),
                "files": [file_record(raw_file, include_sha256=True)],
                "verification": ver,
                "error": None,
                "manual_instructions": None,
            }
        except Exception as exc:
            log(f"[adult] Existing file failed verification ({exc}); re-downloading.")

    openml_cfg = cfg["openml"]
    openml_source = f"openml://{openml_cfg['name']}/v{openml_cfg['version']}/id={openml_cfg['data_id']}"

    try:
        staging_dir.mkdir(parents=True, exist_ok=True)
        tmp_csv = staging_dir / "adult.csv.part"

        try:
            log(
                f"[adult] Fetching OpenML '{openml_cfg['name']}' version={openml_cfg['version']} (cache=False)..."
            )
            bunch = fetch_openml(
                name=openml_cfg["name"],
                version=openml_cfg["version"],
                as_frame=True,
                cache=False,
            )
            df = bunch.frame
            if df is None:
                df = pd.concat([bunch.data, bunch.target], axis=1)
            df.to_csv(tmp_csv, index=False)
            os.replace(tmp_csv, raw_file)
            ver = verify_adult(raw_file, cfg)
            log(f"[adult] Verified from OpenML: rows={ver['counts']['total_rows']}")
            return {
                "dataset": "adult",
                "modality": "tabular",
                "status": "verified",
                "source_type": "openml",
                "source_url": openml_source,
                "fallback_used": False,
                "skipped_download": False,
                "downloaded_at_utc": utc_now_iso(),
                "files": [file_record(raw_file, include_sha256=True)],
                "verification": ver,
                "error": None,
                "manual_instructions": None,
            }
        except Exception as openml_exc:
            log(f"[adult] OpenML fetch failed ({openml_exc}); trying UCI fallback...")
            uci = cfg["uci_fallback"]
            data_local = staging_dir / "adult.data"
            test_local = staging_dir / "adult.test"
            stream_download_to_path(
                session=session,
                url=uci["data_url"],
                dest_path=data_local,
                staging_dir=staging_dir,
                expected_kind="text",
            )
            stream_download_to_path(
                session=session,
                url=uci["test_url"],
                dest_path=test_local,
                staging_dir=staging_dir,
                expected_kind="text",
            )
            df_train = pd.read_csv(
                data_local,
                names=OPENML_ADULT_COLUMNS,
                skipinitialspace=True,
                na_values="?",
            )
            df_test = pd.read_csv(
                test_local,
                names=OPENML_ADULT_COLUMNS,
                skiprows=1,
                skipinitialspace=True,
                na_values="?",
            )
            df_test["class"] = df_test["class"].astype(str).str.rstrip(".")
            df_all = pd.concat([df_train, df_test], ignore_index=True)
            df_all.to_csv(tmp_csv, index=False)
            os.replace(tmp_csv, raw_file)
            ver = verify_adult(raw_file, cfg)
            log(f"[adult] Verified from UCI fallback: rows={ver['counts']['total_rows']}")
            return {
                "dataset": "adult",
                "modality": "tabular",
                "status": "verified",
                "source_type": "http_uci",
                "source_url": f"{uci['data_url']} + {uci['test_url']}",
                "fallback_used": True,
                "skipped_download": False,
                "downloaded_at_utc": utc_now_iso(),
                "files": [file_record(raw_file, include_sha256=True)],
                "verification": ver,
                "error": None,
                "manual_instructions": None,
            }
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# UTKFace
# ---------------------------------------------------------------------------


def _classify_utk_malformed(name: str) -> str:
    if name != name.strip() or " " in name:
        return "contains_whitespace"
    if not (name.endswith(".jpg") or name.endswith(".jpg.chip.jpg")):
        return "invalid_extension"
    stem = name[: -len(".jpg.chip.jpg")] if name.endswith(".jpg.chip.jpg") else name[: -len(".jpg")]
    parts = stem.split("_")
    if len(parts) != 4:
        return f"expected_4_underscore_parts_got_{len(parts)}"
    age_s, gender_s, race_s, dt_s = parts
    if not age_s.isdigit():
        return "non_numeric_age"
    if gender_s not in ("0", "1"):
        return f"invalid_gender_{gender_s!r}"
    if race_s not in ("0", "1", "2", "3", "4"):
        return f"invalid_race_{race_s!r}"
    if not dt_s.isdigit():
        return "non_numeric_datetime"
    return "regex_mismatch"


def _extract_utkface_tar(archive_path: Path, raw_dir: Path) -> int:
    extracted = 0
    raw_resolved = raw_dir.resolve()
    with tarfile.open(archive_path, "r:gz") as tar:
        for member in tar.getmembers():
            if not member.isreg():
                continue
            raw_name = member.name.replace("\\", "/")
            if raw_name.startswith("/") or ".." in raw_name.split("/"):
                raise DownloadIntegrityError(f"Unsafe tar member path: {member.name!r}")
            rel_name = raw_name[len("UTKFace/") :] if raw_name.startswith("UTKFace/") else raw_name
            rel_name = rel_name.lstrip("/")
            if not rel_name:
                continue
            target = (raw_dir / rel_name).resolve()
            if not target.is_relative_to(raw_resolved):
                raise DownloadIntegrityError(f"Tar path traversal blocked: {member.name!r}")
            member.name = rel_name
            tar.extract(member, path=raw_dir, filter="data")
            extracted += 1
    return extracted


def verify_utkface(raw_dir: Path, cfg: dict[str, Any], write_malformed_log: bool = True) -> dict[str, Any]:
    pattern = re.compile(cfg["filename_regex"])
    malformed_log_path = resolve_path(cfg["malformed_log"])
    valid_min, valid_max = cfg["expected_valid_range"]

    valid_count = 0
    total_bytes = 0
    gender_counts: dict[int, int] = {0: 0, 1: 0}
    race_counts: dict[int, int] = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0}
    malformed_entries: list[tuple[str, str]] = []

    for path in raw_dir.rglob("*"):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(raw_dir).parts
        if ".staging" in rel_parts:
            continue
        if path.suffix.lower() in (".log", ".json", ".gz", ".tar", ".zip"):
            continue
        match = pattern.fullmatch(path.name)
        if match is None:
            reason = _classify_utk_malformed(path.name)
            malformed_entries.append((path.relative_to(raw_dir).as_posix(), reason))
            continue
        gender = int(match.group("gender"))
        race = int(match.group("race"))
        gender_counts[gender] = gender_counts.get(gender, 0) + 1
        race_counts[race] = race_counts.get(race, 0) + 1
        valid_count += 1
        total_bytes += path.stat().st_size

    malformed_entries.sort(key=lambda item: item[0])
    if write_malformed_log:
        malformed_log_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# UTKFace malformed filenames (filename_regex mismatch)",
            f"# Total malformed: {len(malformed_entries)}",
            *[f"{fname}\t{reason}" for fname, reason in malformed_entries],
        ]
        malformed_log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if not (valid_min <= valid_count <= valid_max):
        raise ValueError(
            f"UTKFace valid image count {valid_count} outside expected range [{valid_min}, {valid_max}]"
        )
    if gender_counts[0] == 0 or gender_counts[1] == 0:
        raise ValueError(f"UTKFace missing gender class: {gender_counts}")
    if race_counts[0] == 0 or sum(race_counts[r] for r in (1, 2, 3, 4)) == 0:
        raise ValueError(f"UTKFace missing White/Non-White race groups: {race_counts}")

    return {
        "passed": True,
        "counts": {
            "valid_images": valid_count,
            "malformed_images": len(malformed_entries),
            "total_image_bytes": total_bytes,
            "gender": {str(k): int(v) for k, v in gender_counts.items()},
            "race": {str(k): int(v) for k, v in race_counts.items()},
        },
        "warnings": (
            [f"Logged {len(malformed_entries)} malformed filename(s) to {rel_to_root(malformed_log_path)}."]
            if malformed_entries
            else []
        ),
    }


def _copy_extracted_utkface_from_staging(staging_extract: Path, raw_dir: Path) -> None:
    for path in staging_extract.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() in (".zip", ".gz", ".tar", ".json", ".log"):
            continue
        if path.name.lower().endswith(".jpg"):
            dest = raw_dir / path.name
            os.replace(path, dest)


def run_utkface(
    session: requests.Session,
    cfg: dict[str, Any],
    existing_meta: dict[str, Any] | None,
    force: bool,
    keep_archives: bool,
) -> dict[str, Any]:
    raw_dir = resolve_path(cfg["raw_dir"])
    malformed_log_path = resolve_path(cfg["malformed_log"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    staging_dir = raw_dir / ".staging"

    if not force and malformed_log_path.is_file():
        try:
            ver = verify_utkface(raw_dir, cfg, write_malformed_log=False)
            log(
                f"[utkface] Already verified on disk (valid={ver['counts']['valid_images']}, "
                f"malformed={ver['counts']['malformed_images']}); skipping download."
            )
            return {
                "dataset": "utkface",
                "modality": "vision",
                "status": "verified",
                "source_type": (existing_meta or {}).get("source_type", "huggingface"),
                "source_url": (existing_meta or {}).get(
                    "source_url",
                    f"hf://{cfg['hf_mirror']}/{cfg['hf_archive']}",
                ),
                "fallback_used": bool((existing_meta or {}).get("fallback_used", False)),
                "skipped_download": True,
                "downloaded_at_utc": (existing_meta or {}).get(
                    "downloaded_at_utc", utc_now_iso()
                ),
                "files": [file_record(malformed_log_path, include_sha256=True)],
                "verification": ver,
                "error": None,
                "manual_instructions": None,
            }
        except Exception as exc:
            log(f"[utkface] Existing files failed verification ({exc}); downloading fresh copy.")

    free_bytes = shutil.disk_usage(raw_dir).free
    if free_bytes < MIN_FREE_BYTES_UTKFACE:
        err = (
            f"Insufficient free disk space for UTKFace: {free_bytes / (1024**3):.2f} GiB free, "
            f"require >= 0.50 GiB."
        )
        log(f"[utkface] {err}")
        return {
            "dataset": "utkface",
            "modality": "vision",
            "status": "failed",
            "source_type": "disk_check",
            "source_url": None,
            "fallback_used": False,
            "skipped_download": False,
            "downloaded_at_utc": utc_now_iso(),
            "files": [],
            "verification": {"passed": False, "counts": {}, "warnings": []},
            "error": err,
            "manual_instructions": "Free at least 0.5 GiB on C:\\ and re-run --vision.",
        }

    source_type = "huggingface"
    source_url = ""
    fallback_used = False

    try:
        if has_kaggle_credentials():
            try:
                import kagglehub

                log(f"[utkface] Kaggle credentials found; downloading {cfg['kaggle_slug']}...")
                kaggle_dir = staging_dir / "kaggle"
                kaggle_dir.mkdir(parents=True, exist_ok=True)
                downloaded_path = Path(
                    kagglehub.dataset_download(cfg["kaggle_slug"], output_dir=str(kaggle_dir))
                )
                _copy_extracted_utkface_from_staging(downloaded_path, raw_dir)
                source_type = "kagglehub"
                source_url = f"kaggle://{cfg['kaggle_slug']}"
                ver = verify_utkface(raw_dir, cfg, write_malformed_log=True)
                log(f"[utkface] Verified via Kaggle: {ver['counts']}")
                return {
                    "dataset": "utkface",
                    "modality": "vision",
                    "status": "verified",
                    "source_type": source_type,
                    "source_url": source_url,
                    "fallback_used": False,
                    "skipped_download": False,
                    "downloaded_at_utc": utc_now_iso(),
                    "files": [file_record(malformed_log_path, include_sha256=True)],
                    "verification": ver,
                    "error": None,
                    "manual_instructions": None,
                }
            except Exception as exc:
                log(f"[utkface] Kaggle download failed ({exc}); falling back to Hugging Face...")
                fallback_used = True
        else:
            log("[utkface] Kaggle credentials not found; using public Hugging Face mirror.")

        archive_name = cfg["hf_archive"]
        archive_staging = staging_dir / archive_name
        repo_id = cfg["hf_mirror"]
        log(f"[utkface] Streaming {repo_id}/{archive_name} ...")
        _, url = stream_hf_file(
            session=session,
            repo_id=repo_id,
            filename=archive_name,
            dest_path=archive_staging,
            staging_dir=staging_dir,
            expected_kind="tar.gz",
        )
        source_url = url
        log(f"[utkface] Extracting {archive_name} into {rel_to_root(raw_dir)} ...")
        extracted_n = _extract_utkface_tar(archive_staging, raw_dir)
        log(f"[utkface] Extracted {extracted_n} files; verifying filenames...")
        ver = verify_utkface(raw_dir, cfg, write_malformed_log=True)
        if keep_archives and archive_staging.is_file():
            os.replace(archive_staging, raw_dir / archive_name)
        log(f"[utkface] Verified: {ver['counts']}")
        return {
            "dataset": "utkface",
            "modality": "vision",
            "status": "verified",
            "source_type": source_type,
            "source_url": source_url,
            "fallback_used": fallback_used,
            "skipped_download": False,
            "downloaded_at_utc": utc_now_iso(),
            "files": [file_record(malformed_log_path, include_sha256=True)],
            "verification": ver,
            "error": None,
            "manual_instructions": None,
        }
    except Exception as exc:
        err = f"UTKFace download/verification failed: {exc}"
        log(f"[utkface] ERROR: {err}")
        return {
            "dataset": "utkface",
            "modality": "vision",
            "status": "failed",
            "source_type": source_type,
            "source_url": source_url or f"hf://{cfg['hf_mirror']}/{cfg['hf_archive']}",
            "fallback_used": fallback_used,
            "skipped_download": False,
            "downloaded_at_utc": utc_now_iso(),
            "files": [],
            "verification": {"passed": False, "counts": {}, "warnings": []},
            "error": err,
            "manual_instructions": (
                f"Configure Kaggle credentials (~/.kaggle/kaggle.json) for {cfg['kaggle_slug']} "
                f"or manually extract UTKFace images into {rel_to_root(raw_dir)}/."
            ),
        }
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# CelebA
# ---------------------------------------------------------------------------


def _count_jpgs_fast(img_dir: Path) -> tuple[int, int]:
    count = 0
    total_bytes = 0
    if not img_dir.is_dir():
        return 0, 0
    with os.scandir(img_dir) as it:
        for entry in it:
            if entry.is_file() and entry.name.lower().endswith(".jpg"):
                count += 1
                total_bytes += entry.stat().st_size
    return count, total_bytes


def verify_celeba(raw_dir: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    img_dir = resolve_path(cfg["img_dir"])
    attr_file = resolve_path(cfg["attr_file"])
    part_file = resolve_path(cfg["partition_file"])
    expected = cfg["expected_counts"]

    check_local_file_not_html(attr_file)
    check_local_file_not_html(part_file)

    img_count, img_bytes = _count_jpgs_fast(img_dir)
    if img_count != expected["total"]:
        raise ValueError(
            f"CelebA image count mismatch in {img_dir}: got {img_count}, expected {expected['total']}"
        )

    part_counts = {0: 0, 1: 0, 2: 0}
    part_total = 0
    with part_file.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 2:
                raise ValueError(f"Malformed partition line in {part_file}: {line!r}")
            pid = int(parts[1])
            if pid not in part_counts:
                raise ValueError(f"Invalid partition id {pid} in {part_file}")
            part_counts[pid] += 1
            part_total += 1

    if (
        part_total != expected["total"]
        or part_counts[0] != expected["train"]
        or part_counts[1] != expected["val"]
        or part_counts[2] != expected["test"]
    ):
        raise ValueError(
            f"CelebA partition counts mismatch: {part_counts} (total={part_total}), expected "
            f"train={expected['train']}, val={expected['val']}, test={expected['test']}"
        )

    required_attrs = list(cfg["required_attributes"])
    attr_pos_counts = {a: 0 for a in required_attrs}
    attr_neg_counts = {a: 0 for a in required_attrs}

    with attr_file.open("r", encoding="utf-8") as f:
        count_line = f.readline().strip()
        if not count_line.isdigit() or int(count_line) != expected["total"]:
            raise ValueError(
                f"CelebA attr_file line 0 mismatch: {count_line!r}, expected {expected['total']}"
            )
        header_cols = f.readline().split()
        if len(header_cols) != 40:
            raise ValueError(f"CelebA expected 40 attribute headers, got {len(header_cols)}")
        idx_map: dict[str, int] = {}
        for req in required_attrs:
            if req not in header_cols:
                raise ValueError(f"CelebA missing required attribute '{req}' in {attr_file}")
            idx_map[req] = header_cols.index(req) + 1  # +1 for filename token

        attr_rows = 0
        for line in f:
            tokens = line.split()
            if not tokens:
                continue
            if len(tokens) != 41:
                raise ValueError(f"CelebA expected 41 tokens per attr row, got {len(tokens)}")
            for req, tok_idx in idx_map.items():
                raw_val = int(tokens[tok_idx])
                if raw_val not in (-1, 1):
                    raise ValueError(f"CelebA attribute '{req}' has invalid raw value {raw_val}")
                mapped = 1 if raw_val == 1 else 0
                if mapped == 1:
                    attr_pos_counts[req] += 1
                else:
                    attr_neg_counts[req] += 1
            attr_rows += 1

    if attr_rows != expected["total"]:
        raise ValueError(
            f"CelebA attr row count mismatch: got {attr_rows}, expected {expected['total']}"
        )

    return {
        "passed": True,
        "counts": {
            "total_images": img_count,
            "total_image_bytes": img_bytes,
            "partitions": {
                "train": part_counts[0],
                "val": part_counts[1],
                "test": part_counts[2],
            },
            "attributes_mapped_0_1": {
                a: {"0": attr_neg_counts[a], "1": attr_pos_counts[a]} for a in required_attrs
            },
        },
        "warnings": [],
    }


def _extract_celeba_zip(zip_path: Path, raw_dir: Path, img_dir: Path) -> int:
    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = zf.infolist()
        file_infos = [i for i in infos if not i.is_dir()]
        has_prefix = any(i.filename.replace("\\", "/").startswith("img_align_celeba/") for i in file_infos)
        all_prefixed = all(i.filename.replace("\\", "/").startswith("img_align_celeba/") for i in file_infos)

        if has_prefix and not all_prefixed:
            raise DownloadIntegrityError("Inconsistent directory prefixes inside img_align_celeba.zip")

        extract_root = raw_dir if all_prefixed else img_dir
        extract_root.mkdir(parents=True, exist_ok=True)
        root_resolved = extract_root.resolve()

        extracted = 0
        total = len(file_infos)
        for info in file_infos:
            norm_name = info.filename.replace("\\", "/")
            if norm_name.startswith("/") or ".." in norm_name.split("/"):
                raise DownloadIntegrityError(f"Unsafe zip member path: {info.filename!r}")
            target = (extract_root / norm_name).resolve()
            if not target.is_relative_to(root_resolved):
                raise DownloadIntegrityError(f"Zip path traversal blocked: {info.filename!r}")
            zf.extract(info, path=extract_root)
            extracted += 1
            if extracted % 40000 == 0:
                log(f"  extracted {extracted} / {total} CelebA images...")

    # Guard against accidental double-nesting if nested zip structure ever occurred
    nested = img_dir / "img_align_celeba"
    if nested.is_dir() and not any(img_dir.glob("*.jpg")):
        log("[celeba] Detected nested img_align_celeba/img_align_celeba/; flattening...")
        with os.scandir(nested) as it:
            for entry in it:
                os.replace(entry.path, img_dir / entry.name)
        nested.rmdir()

    return extracted


def _relocate_kaggle_celeba(kaggle_root: Path, raw_dir: Path, img_dir: Path) -> None:
    for fname in ("list_attr_celeba.txt", "list_eval_partition.txt", "identity_CelebA.txt"):
        matches = list(kaggle_root.rglob(fname))
        if matches:
            os.replace(matches[0], raw_dir / fname)

    zip_matches = list(kaggle_root.rglob("img_align_celeba.zip"))
    if zip_matches:
        _extract_celeba_zip(zip_matches[0], raw_dir, img_dir)
        return

    # Find folder containing 000001.jpg directly
    for cand in kaggle_root.rglob("000001.jpg"):
        src_img_dir = cand.parent
        if src_img_dir.resolve() != img_dir.resolve():
            if img_dir.exists() and not any(img_dir.iterdir()):
                img_dir.rmdir()
            os.replace(src_img_dir, img_dir)
        return


def run_celeba(
    session: requests.Session,
    cfg: dict[str, Any],
    existing_meta: dict[str, Any] | None,
    force: bool,
    keep_archives: bool,
) -> dict[str, Any]:
    raw_dir = resolve_path(cfg["raw_dir"])
    img_dir = resolve_path(cfg["img_dir"])
    attr_file = resolve_path(cfg["attr_file"])
    part_file = resolve_path(cfg["partition_file"])
    id_file = raw_dir / "identity_CelebA.txt"
    raw_dir.mkdir(parents=True, exist_ok=True)
    staging_dir = raw_dir / ".staging"

    if not force and img_dir.is_dir() and attr_file.is_file() and part_file.is_file():
        try:
            ver = verify_celeba(raw_dir, cfg)
            log(
                f"[celeba] Already verified on disk (images={ver['counts']['total_images']}); skipping download."
            )
            files_list = [
                file_record(attr_file, include_sha256=True),
                file_record(part_file, include_sha256=True),
            ]
            if id_file.is_file():
                files_list.append(file_record(id_file, include_sha256=True))
            return {
                "dataset": "celeba",
                "modality": "vision",
                "status": "verified",
                "source_type": (existing_meta or {}).get("source_type", "huggingface"),
                "source_url": (existing_meta or {}).get(
                    "source_url", f"hf://{cfg['hf_mirror']}"
                ),
                "fallback_used": bool((existing_meta or {}).get("fallback_used", False)),
                "skipped_download": True,
                "downloaded_at_utc": (existing_meta or {}).get(
                    "downloaded_at_utc", utc_now_iso()
                ),
                "files": files_list,
                "verification": ver,
                "error": None,
                "manual_instructions": None,
            }
        except Exception as exc:
            log(f"[celeba] Existing files failed verification ({exc}); downloading fresh copy.")

    free_bytes = shutil.disk_usage(raw_dir).free
    if free_bytes < MIN_FREE_BYTES_CELEBA:
        err = (
            f"Insufficient free disk space for CelebA: {free_bytes / (1024**3):.2f} GiB free, "
            f"require >= 4.00 GiB (1.44 GB zip + ~1.8 GB extracted)."
        )
        log(f"[celeba] {err}")
        return {
            "dataset": "celeba",
            "modality": "vision",
            "status": "failed",
            "source_type": "disk_check",
            "source_url": None,
            "fallback_used": False,
            "skipped_download": False,
            "downloaded_at_utc": utc_now_iso(),
            "files": [],
            "verification": {"passed": False, "counts": {}, "warnings": []},
            "error": err,
            "manual_instructions": (
                "Free at least 4.0 GiB on C:\\ (e.g., clean pip/uv caches) and re-run --vision."
            ),
        }

    source_type = "huggingface"
    source_url = ""
    fallback_used = False

    try:
        if has_kaggle_credentials():
            try:
                import kagglehub

                log(f"[celeba] Kaggle credentials found; downloading {cfg['kaggle_slug']}...")
                kaggle_dir = staging_dir / "kaggle"
                kaggle_dir.mkdir(parents=True, exist_ok=True)
                downloaded_path = Path(
                    kagglehub.dataset_download(cfg["kaggle_slug"], output_dir=str(kaggle_dir))
                )
                _relocate_kaggle_celeba(downloaded_path, raw_dir, img_dir)
                source_type = "kagglehub"
                source_url = f"kaggle://{cfg['kaggle_slug']}"
                ver = verify_celeba(raw_dir, cfg)
                files_list = [
                    file_record(attr_file, include_sha256=True),
                    file_record(part_file, include_sha256=True),
                ]
                if id_file.is_file():
                    files_list.append(file_record(id_file, include_sha256=True))
                log(f"[celeba] Verified via Kaggle: images={ver['counts']['total_images']}")
                return {
                    "dataset": "celeba",
                    "modality": "vision",
                    "status": "verified",
                    "source_type": source_type,
                    "source_url": source_url,
                    "fallback_used": False,
                    "skipped_download": False,
                    "downloaded_at_utc": utc_now_iso(),
                    "files": files_list,
                    "verification": ver,
                    "error": None,
                    "manual_instructions": None,
                }
            except Exception as exc:
                log(f"[celeba] Kaggle download failed ({exc}); falling back to Hugging Face...")
                fallback_used = True
        else:
            log("[celeba] Kaggle credentials not found; using public Hugging Face mirror.")

        repo_id = cfg["hf_mirror"]
        txt_files = [
            ("list_attr_celeba.txt", attr_file),
            ("list_eval_partition.txt", part_file),
            ("identity_CelebA.txt", id_file),
        ]
        downloaded_urls: list[str] = []
        for fname, dest in txt_files:
            log(f"[celeba] Streaming {repo_id}/{fname} ...")
            _, url = stream_hf_file(
                session=session,
                repo_id=repo_id,
                filename=fname,
                dest_path=dest,
                staging_dir=staging_dir,
                expected_kind="text",
            )
            downloaded_urls.append(url)

        zip_name = "img_align_celeba.zip"
        zip_staging = staging_dir / zip_name
        log(f"[celeba] Streaming {repo_id}/{zip_name} (~1.44 GB) into .staging/ ...")
        _, zip_url = stream_hf_file(
            session=session,
            repo_id=repo_id,
            filename=zip_name,
            dest_path=zip_staging,
            staging_dir=staging_dir,
            expected_kind="zip",
        )
        downloaded_urls.append(zip_url)
        source_url = f"hf://{repo_id} ({zip_url})"

        log(f"[celeba] Extracting {zip_name} into {rel_to_root(raw_dir)} ...")
        extracted_n = _extract_celeba_zip(zip_staging, raw_dir, img_dir)
        log(f"[celeba] Extracted {extracted_n} files; verifying splits and attributes...")
        ver = verify_celeba(raw_dir, cfg)

        if keep_archives and zip_staging.is_file():
            os.replace(zip_staging, raw_dir / zip_name)

        files_list = [
            file_record(attr_file, include_sha256=True),
            file_record(part_file, include_sha256=True),
            file_record(id_file, include_sha256=True),
        ]
        log(f"[celeba] Verified: images={ver['counts']['total_images']}, partitions={ver['counts']['partitions']}")
        return {
            "dataset": "celeba",
            "modality": "vision",
            "status": "verified",
            "source_type": source_type,
            "source_url": source_url,
            "fallback_used": fallback_used,
            "skipped_download": False,
            "downloaded_at_utc": utc_now_iso(),
            "files": files_list,
            "verification": ver,
            "error": None,
            "manual_instructions": None,
        }
    except Exception as exc:
        free_now = shutil.disk_usage(raw_dir).free
        parquet_note = ""
        if free_now < MIN_FREE_BYTES_CELEBA_PARQUET:
            parquet_note = (
                f" Skipping 10.5 GB '{cfg.get('hf_parquet_fallback', 'flwrlabs/celeba')}' "
                f"parquet fallback because free disk ({free_now / (1024**3):.2f} GiB) < 12 GiB."
            )
        err = f"CelebA download/verification failed: {exc}.{parquet_note}"
        log(f"[celeba] ERROR: {err}")
        return {
            "dataset": "celeba",
            "modality": "vision",
            "status": "manual_required",
            "source_type": source_type,
            "source_url": source_url or f"hf://{cfg['hf_mirror']}",
            "fallback_used": fallback_used,
            "skipped_download": False,
            "downloaded_at_utc": utc_now_iso(),
            "files": [],
            "verification": {"passed": False, "counts": {}, "warnings": []},
            "error": err,
            "manual_instructions": (
                f"Set Kaggle API credentials (~/.kaggle/kaggle.json or KAGGLE_USERNAME + KAGGLE_KEY) "
                f"for '{cfg['kaggle_slug']}', or download 'img_align_celeba.zip', 'list_attr_celeba.txt', "
                f"'list_eval_partition.txt', and 'identity_CelebA.txt' from '{cfg['hf_mirror']}' into "
                f"{rel_to_root(raw_dir)}/ and re-run --vision."
            ),
        }
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# UrbanCars
# ---------------------------------------------------------------------------


def build_urbancars_instructions(cfg: dict[str, Any]) -> str:
    return f"""# UrbanCars Setup Instructions

## Why UrbanCars Was Not Auto-Downloaded
1. **No pre-built archive on Hugging Face or Kaggle:** Neither Hugging Face (`huggingface.co`) nor Kaggle hosts a standalone pre-generated UrbanCars dataset archive without downloading the full upstream datasets.
2. **Large Upstream Prerequisites (>46 GiB raw + extracted):** The official generator in `{cfg['external_repo_dir']}/scripts/prepare_dataset_models/create_urbancars.sh` requires downloading and extracting:
   - **MS-COCO 2017** (`train2017.zip` ~18.0 GiB + `val2017.zip` ~1.0 GiB) -> `data/coco/`
   - **Places365 Standard (256x256)** (`places365standard_easyformat.tar` ~24.85 GiB) -> `data/places/`
   - **LVIS v1** (`lvis_v1_train.json.zip` + `lvis_v1_val.json.zip`) -> `data/lvis/`
   - **Stanford Cars** (`cars_train.tgz`, `cars_test.tgz`, `car_devkit.tgz`, `cars_test_annos_withlabels.mat`) -> `data/stanford_cars/`
   - **MaskFormer Swin-L Panoptic Weights** (`model_final_7505c4.pkl`) -> `exp/weights/maskformer_panoptic_swin_large.pkl`
   - Total space required safely exceeds **50 GiB** (`>46 GiB` compressed/raw plus extracted masks and composite images).
3. **Broken Stanford Cars Upstream URL (HTTP 404):** `create_urbancars.sh` fetches Stanford Cars from `http://ai.stanford.edu/~jkrause/car196/...`, which currently returns **HTTP 404**. You must obtain `cars_train.tgz`, `cars_test.tgz`, `car_devkit.tgz`, and `cars_test_annos_withlabels.mat` from an alternative mirror (e.g., Kaggle/academic archive) and place them under `data/stanford_cars/` before running segmentation/generation.

## Generation Flags & Output Layout
Run from `{cfg['external_repo_dir']}/` once >=50 GiB of free disk space and the Stanford Cars mirror files are ready:

```bash
# 1. Segment car masks with MaskFormer Swin-L
python create_datasets/urbancars/predict_car_mask.py --split train
python create_datasets/urbancars/predict_car_mask.py --split test

# 2. Generate UrbanCars splits (default ratios: bg=0.95, co_occur_obj=0.95)
python create_datasets/urbancars/gen_urbancars.py --split train --num_train 4000 --bg_ratio 0.95 --co_occur_obj_ratio 0.95
python create_datasets/urbancars/gen_urbancars.py --split val --num_val 500
python create_datasets/urbancars/gen_urbancars.py --split test --num_test 500
```

Expected generated output directory structure:
```text
data/urbancars/bg-0.95_co_occur_obj-0.95/
├── train/
│   ├── obj-urban_bg-urban_co_occur_obj-urban/
│   ├── obj-urban_bg-urban_co_occur_obj-country/
│   └── ... (8 combinations of obj/bg/co_occur_obj in {{urban, country}})
├── val/
└── test/
```

LFO-Eraser config (`configs/defaults.yaml`):
- `target_col`: `{cfg['target_col']}` (`{cfg['target_classes']}`)
- `bias_cols`: `{cfg['bias_cols']}`
- `train_correlation`: `{cfg['train_correlation']}` (`doubly_uncommon_fraction_per_class: {cfg['doubly_uncommon_fraction_per_class']}`)

## CLI Safety Gate
`scripts/download_datasets.py --urbancars` clones `{cfg['repo_url']}` into `{cfg['external_repo_dir']}/` and writes this file without risking disk exhaustion. Actual generation is strictly gated behind:
```bash
python scripts/download_datasets.py --urbancars --generate-urbancars
```
and enforces a pre-flight check requiring **>= 50 GiB** free disk space.
"""


def run_urbancars(
    cfg: dict[str, Any],
    force: bool,
    generate: bool,
) -> dict[str, Any]:
    raw_dir = resolve_path(cfg["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    repo_dir = resolve_path(cfg["external_repo_dir"])
    instructions_path = resolve_path(cfg["setup_instructions_file"])
    repo_url = cfg["repo_url"]

    repo_dir.parent.mkdir(parents=True, exist_ok=True)
    cloned_fresh = False
    if (repo_dir / ".git").is_dir() and not force:
        log(f"[urbancars] Repo already cloned at {rel_to_root(repo_dir)}; skipping git clone.")
    else:
        if repo_dir.exists() and force:
            shutil.rmtree(repo_dir)
        if not repo_dir.exists():
            log(f"[urbancars] Cloning {repo_url} into {rel_to_root(repo_dir)} ...")
            subprocess.run(
                ["git", "clone", "--depth", "1", repo_url, str(repo_dir)],
                check=True,
            )
            cloned_fresh = True
        else:
            log(f"[urbancars] Directory {rel_to_root(repo_dir)} already exists; skipping clone.")

    create_sh = repo_dir / "scripts" / "prepare_dataset_models" / "create_urbancars.sh"
    gen_py = repo_dir / "create_datasets" / "urbancars" / "gen_urbancars.py"
    if not create_sh.is_file() or not gen_py.is_file():
        raise FileNotFoundError(
            f"Whac-A-Mole clone missing expected scripts: {create_sh}, {gen_py}"
        )

    instructions_path.write_text(build_urbancars_instructions(cfg), encoding="utf-8")
    log(f"[urbancars] Wrote setup instructions to {rel_to_root(instructions_path)}")

    if generate:
        free_bytes = shutil.disk_usage(raw_dir).free
        if free_bytes < MIN_FREE_BYTES_URBANCARS_GEN:
            err = (
                f"Cannot generate UrbanCars: free disk space is {free_bytes / (1024**3):.2f} GiB, "
                f"below required 50.00 GiB safety threshold (>46 GiB COCO+Places365+Cars+weights). "
                f"Also note Stanford Cars http://ai.stanford.edu/~jkrause/car196/... returns HTTP 404."
            )
            log(f"[urbancars] ERROR: {err}")
            return {
                "dataset": "urbancars",
                "modality": "vision",
                "status": "failed",
                "source_type": "git",
                "source_url": repo_url,
                "fallback_used": False,
                "skipped_download": not cloned_fresh,
                "downloaded_at_utc": utc_now_iso(),
                "files": [file_record(instructions_path, include_sha256=True)],
                "verification": {
                    "passed": False,
                    "counts": {"repo_present": True},
                    "warnings": [],
                },
                "error": err,
                "manual_instructions": f"See {rel_to_root(instructions_path)}.",
            }
        # Even with >= 50 GiB, Stanford Cars URL is HTTP 404 unless manually mirrored
        manual_err = (
            "Automatic UrbanCars generation aborted: upstream Stanford Cars URLs in "
            "create_urbancars.sh (http://ai.stanford.edu/~jkrause/car196/...) return HTTP 404. "
            "Follow SETUP_INSTRUCTIONS.md to provide a manual Stanford Cars mirror."
        )
        return {
            "dataset": "urbancars",
            "modality": "vision",
            "status": "manual_required",
            "source_type": "git",
            "source_url": repo_url,
            "fallback_used": False,
            "skipped_download": not cloned_fresh,
            "downloaded_at_utc": utc_now_iso(),
            "files": [file_record(instructions_path, include_sha256=True)],
            "verification": {"passed": True, "counts": {"repo_present": True}, "warnings": [manual_err]},
            "error": manual_err,
            "manual_instructions": f"See {rel_to_root(instructions_path)}.",
        }

    return {
        "dataset": "urbancars",
        "modality": "vision",
        "status": "instructions_only",
        "source_type": "git",
        "source_url": repo_url,
        "fallback_used": False,
        "skipped_download": not cloned_fresh,
        "downloaded_at_utc": utc_now_iso(),
        "files": [file_record(instructions_path, include_sha256=True)],
        "verification": {
            "passed": True,
            "counts": {
                "repo_present": True,
                "create_urbancars_sh_present": True,
                "gen_urbancars_py_present": True,
            },
            "warnings": [
                "Pre-built UrbanCars archive unavailable; generation (>46 GiB + dead Stanford Cars URL) "
                "gated behind --urbancars --generate-urbancars and >=50 GiB free disk."
            ],
        },
        "error": None,
        "manual_instructions": f"See {rel_to_root(instructions_path)} for >46 GiB manual setup steps.",
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and verify LFO-Eraser datasets (resilient, idempotent, disk-safe)."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help=f"Path to YAML config (default: {DEFAULT_CONFIG_PATH})",
    )
    parser.add_argument("--tabular", action="store_true", help="Download & verify COMPAS, LSAC, Adult")
    parser.add_argument("--vision", action="store_true", help="Download & verify UTKFace then CelebA")
    parser.add_argument(
        "--urbancars",
        action="store_true",
        help="Clone Whac-A-Mole and generate UrbanCars SETUP_INSTRUCTIONS.md",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run --tabular, --vision, and --urbancars setup",
    )
    parser.add_argument(
        "--dataset",
        nargs="+",
        choices=list(DATASET_ORDER),
        help="Explicit dataset subset to run (e.g., --dataset compas lsac)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download/re-extraction even if already verified on disk",
    )
    parser.add_argument(
        "--keep-archives",
        action="store_true",
        help="Keep downloaded .zip/.tar.gz archive after extraction (default deletes to save disk)",
    )
    parser.add_argument(
        "--generate-urbancars",
        action="store_true",
        help="Attempt UrbanCars generation (requires --urbancars and >=50 GiB free disk)",
    )

    args = parser.parse_args(argv)
    if not (args.tabular or args.vision or args.urbancars or args.all or args.dataset):
        parser.print_help(sys.stderr)
        sys.exit(2)
    return args


def resolve_selected_datasets(args: argparse.Namespace) -> list[str]:
    selected: set[str] = set()
    if args.all:
        selected.update(DATASET_ORDER)
    if args.tabular:
        selected.update(("compas", "lsac", "adult"))
    if args.vision:
        selected.update(("utkface", "celeba"))
    if args.urbancars:
        selected.add("urbancars")
    if args.dataset:
        selected.update(args.dataset)
    # Enforce canonical order (notably utkface before celeba)
    return [name for name in DATASET_ORDER if name in selected]


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config_path = args.config if args.config.is_absolute() else (Path.cwd() / args.config)
    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    raw_root = resolve_path(config["paths"]["raw_dir"])
    raw_root.mkdir(parents=True, exist_ok=True)
    metadata_path = raw_root / "download_metadata.json"
    metadata = load_metadata(metadata_path)
    datasets_cfg = config["datasets"]

    selected = resolve_selected_datasets(args)
    log(f"Selected datasets (in execution order): {selected}")
    log(f"Free disk space on {raw_root}: {shutil.disk_usage(raw_root).free / (1024**3):.2f} GiB")

    session = build_http_session()
    tabular_failures: list[str] = []
    vision_notes: list[str] = []
    urbancars_failed = False

    for name in selected:
        ds_cfg = datasets_cfg[name]
        existing = metadata["datasets"].get(name)
        if name == "compas":
            try:
                res = run_compas(session, ds_cfg, existing, force=args.force)
            except Exception as exc:
                res = {
                    "dataset": "compas",
                    "modality": "tabular",
                    "status": "failed",
                    "source_type": "http",
                    "source_url": ds_cfg["source_url"],
                    "fallback_used": False,
                    "skipped_download": False,
                    "downloaded_at_utc": utc_now_iso(),
                    "files": [],
                    "verification": {"passed": False, "counts": {}, "warnings": []},
                    "error": str(exc),
                    "manual_instructions": None,
                }
                tabular_failures.append(f"compas: {exc}")
        elif name == "lsac":
            try:
                res = run_lsac(session, ds_cfg, existing, force=args.force)
            except Exception as exc:
                res = {
                    "dataset": "lsac",
                    "modality": "tabular",
                    "status": "failed",
                    "source_type": "http",
                    "source_url": ds_cfg["source_url"],
                    "fallback_used": False,
                    "skipped_download": False,
                    "downloaded_at_utc": utc_now_iso(),
                    "files": [],
                    "verification": {"passed": False, "counts": {}, "warnings": []},
                    "error": str(exc),
                    "manual_instructions": None,
                }
                tabular_failures.append(f"lsac: {exc}")
        elif name == "adult":
            try:
                res = run_adult(session, ds_cfg, existing, force=args.force)
            except Exception as exc:
                res = {
                    "dataset": "adult",
                    "modality": "tabular",
                    "status": "failed",
                    "source_type": "openml",
                    "source_url": "openml://adult/v2",
                    "fallback_used": False,
                    "skipped_download": False,
                    "downloaded_at_utc": utc_now_iso(),
                    "files": [],
                    "verification": {"passed": False, "counts": {}, "warnings": []},
                    "error": str(exc),
                    "manual_instructions": None,
                }
                tabular_failures.append(f"adult: {exc}")
        elif name == "utkface":
            res = run_utkface(
                session,
                ds_cfg,
                existing,
                force=args.force,
                keep_archives=args.keep_archives,
            )
            if res["status"] not in ("verified",):
                vision_notes.append(f"utkface ({res['status']}): {res.get('error')}")
        elif name == "celeba":
            res = run_celeba(
                session,
                ds_cfg,
                existing,
                force=args.force,
                keep_archives=args.keep_archives,
            )
            if res["status"] not in ("verified",):
                vision_notes.append(f"celeba ({res['status']}): {res.get('error')}")
        elif name == "urbancars":
            try:
                res = run_urbancars(
                    ds_cfg,
                    force=args.force,
                    generate=bool(args.urbancars and args.generate_urbancars),
                )
                if res["status"] == "failed":
                    urbancars_failed = True
            except Exception as exc:
                res = {
                    "dataset": "urbancars",
                    "modality": "vision",
                    "status": "failed",
                    "source_type": "git",
                    "source_url": ds_cfg["repo_url"],
                    "fallback_used": False,
                    "skipped_download": False,
                    "downloaded_at_utc": utc_now_iso(),
                    "files": [],
                    "verification": {"passed": False, "counts": {}, "warnings": []},
                    "error": str(exc),
                    "manual_instructions": None,
                }
                urbancars_failed = True
        else:
            raise ValueError(f"Unknown dataset: {name}")

        metadata["datasets"][name] = res
        save_metadata(metadata_path, metadata, raw_root)

    log(f"Updated metadata at {rel_to_root(metadata_path)}")
    log(f"Remaining free disk space: {shutil.disk_usage(raw_root).free / (1024**3):.2f} GiB")

    if tabular_failures:
        log(f"TABULAR FAILURES: {tabular_failures}")
        return 1
    if urbancars_failed:
        log("UrbanCars generation failed.")
        return 1
    if vision_notes:
        log(f"Vision completed with notices recorded in download_metadata.json: {vision_notes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
