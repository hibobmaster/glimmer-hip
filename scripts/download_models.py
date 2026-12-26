#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "huggingface_hub>=0.30.0",
#   "hf_xet>=1.0.0",
# ]
# ///
"""
Resumable Hugging Face downloader and FITQ 1.0 integrity/pairing verifier for glimmer-hip.

Verifies:
  1. FITQ 1.0 container header layout (magic, version, 64-byte alignment, minimal padding)
  2. meta.signature SHA-256 verification (with signature digits masked to 64 '0's)
  3. meta.weights_sha256 verification over raw header JSON spans
  4. meta.source_files byte size and SHA-256 checks (when present)
  5. Main <-> DFlash-2 drafter pairing (model_type, config_sha256, optional weights_sha256)
  6. Optional streaming SHA-256 verification of full .fitq payloads against *.fitq.sha256
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
from pathlib import Path
from typing import Any

DEFAULT_MAIN_REPO = "bobmaster/Muse-Glimmer-1.5-30B-FITQ-3.80bpw-16GB"
DEFAULT_DRAFTER_REPO = "bobmaster/Muse-Glimmer-1.5-30B-DFlash2-FITQ"
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def is_hex64(value: Any) -> bool:
    return isinstance(value, str) and bool(HEX64_RE.match(value))


def sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _skip_ws(s: str, i: int) -> int:
    n = len(s)
    while i < n and s[i] in " \t\r\n":
        i += 1
    return i


def _scan_json_string_end(s: str, start: int) -> int:
    assert s[start] == '"'
    i = start + 1
    n = len(s)
    while i < n:
        c = s[i]
        if c == "\\":
            i += 2
            continue
        if c == '"':
            return i + 1
        i += 1
    raise ValueError("Unterminated JSON string in FITQ header")


def _scan_json_value_end(s: str, start: int) -> int:
    i = _skip_ws(s, start)
    c = s[i]
    if c == '"':
        return _scan_json_string_end(s, i)
    if c in "{[":
        stack = ["}" if c == "{" else "]"]
        i += 1
        n = len(s)
        while i < n and stack:
            ch = s[i]
            if ch == '"':
                i = _scan_json_string_end(s, i)
                continue
            if ch == "{":
                stack.append("}")
            elif ch == "[":
                stack.append("]")
            elif ch == stack[-1]:
                stack.pop()
            elif ch in "}]":
                raise ValueError(f"Mismatched delimiter '{ch}' at offset {i}")
            i += 1
        if stack:
            raise ValueError("Unterminated JSON container in FITQ header")
        return i
    # number / true / false / null
    j = i
    n = len(s)
    while j < n and s[j] not in ",}] \t\r\n":
        j += 1
    return j


def extract_raw_object_field(obj_text: str, key: str) -> str:
    """Extract the exact raw JSON value span for a direct member `key` of JSON object `obj_text`."""
    i = _skip_ws(obj_text, 0)
    if i >= len(obj_text) or obj_text[i] != "{":
        raise ValueError("Expected JSON object")
    i += 1
    n = len(obj_text)
    while True:
        i = _skip_ws(obj_text, i)
        if i >= n:
            raise ValueError(f"Key {key!r} not found in JSON object")
        if obj_text[i] == "}":
            raise ValueError(f"Key {key!r} not found in JSON object")
        k_end = _scan_json_string_end(obj_text, i)
        cur_key = json.loads(obj_text[i:k_end])
        i = _skip_ws(obj_text, k_end)
        if i >= n or obj_text[i] != ":":
            raise ValueError("Expected ':' after JSON object key")
        v_start = _skip_ws(obj_text, i + 1)
        v_end = _scan_json_value_end(obj_text, v_start)
        if cur_key == key:
            return obj_text[v_start:v_end]
        i = _skip_ws(obj_text, v_end)
        if i < n and obj_text[i] == ",":
            i += 1
            continue
        if i < n and obj_text[i] == "}":
            raise ValueError(f"Key {key!r} not found in JSON object")
        raise ValueError(f"Unexpected character {obj_text[i]!r} while scanning JSON object")


def read_fitq_header(fitq_path: Path) -> tuple[str, dict[str, Any]]:
    file_size = fitq_path.stat().st_size
    if file_size < 64:
        raise ValueError(f"FITQ file too small (<64 bytes): {fitq_path}")
    with fitq_path.open("rb") as f:
        prefix = f.read(16)
        magic = prefix[:4]
        if magic != b"FITQ":
            raise ValueError(f"Invalid FITQ magic {magic!r} in {fitq_path}")
        ver, hdr_len = struct.unpack("<IQ", prefix[4:16])
        if ver != 1:
            raise ValueError(f"Unsupported FITQ version {ver} in {fitq_path}")
        if hdr_len == 0 or ((16 + hdr_len) % 64) != 0 or (16 + hdr_len) > file_size:
            raise ValueError(f"Invalid FITQ header length {hdr_len} in {fitq_path}")
        raw_hdr = f.read(hdr_len)

    stripped = raw_hdr.rstrip(b" ")
    pad = len(raw_hdr) - len(stripped)
    if not stripped or pad >= 64:
        raise ValueError(f"Non-minimal FITQ header padding (pad={pad}) in {fitq_path}")
    hdr_text = stripped.decode("utf-8")
    hdr = json.loads(hdr_text)
    if not isinstance(hdr, dict):
        raise ValueError(f"FITQ header is not a JSON object: {fitq_path}")
    return hdr_text, hdr


def find_single_fitq(folder: Path) -> Path:
    if not folder.is_dir():
        raise FileNotFoundError(f"Model directory does not exist: {folder}")
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix == ".fitq")
    if len(files) != 1:
        raise ValueError(f"Expected exactly 1 *.fitq file in {folder}, found {len(files)}: {files}")
    return files[0]


def verify_sidecar_sha256(fitq_path: Path) -> str:
    sidecar = fitq_path.with_name(fitq_path.name + ".sha256")
    if not sidecar.is_file():
        raise FileNotFoundError(f"Missing SHA-256 sidecar: {sidecar}")
    text = sidecar.read_text(encoding="utf-8").strip()
    expected = text.split()[0].lower()
    if not is_hex64(expected):
        raise ValueError(f"Malformed SHA-256 in {sidecar}: {text!r}")
    print(f"  Streaming SHA-256 over {fitq_path.name} ({fitq_path.stat().st_size / 1e9:.2f} GB)...", flush=True)
    actual = sha256_file(fitq_path)
    if actual != expected:
        raise ValueError(f"Payload SHA-256 mismatch for {fitq_path.name}: expected {expected}, got {actual}")
    return actual


def verify_fitq_package(folder: Path, verify_payload_sha256: bool) -> dict[str, Any]:
    fitq_path = find_single_fitq(folder)
    hdr_text, hdr = read_fitq_header(fitq_path)

    # Top-level FITQ 1.0 schema check
    expected_keys = {"format", "version", "meta", "tensors"}
    if set(hdr.keys()) != expected_keys or hdr["format"] != "FITQ" or hdr["version"] != 1:
        raise ValueError(f"Invalid FITQ 1.0 top-level header keys in {fitq_path}")

    meta = hdr["meta"]
    sig = meta.get("signature")
    wsha = meta.get("weights_sha256")
    if not is_hex64(sig) or not is_hex64(wsha):
        raise ValueError(f"Invalid meta.signature or meta.weights_sha256 in {fitq_path}")

    # 1. Verify meta.signature (with 64 hex chars masked to '0')
    needle = '"signature":"'
    pos1 = hdr_text.find(needle)
    if pos1 == -1 or hdr_text.find(needle, pos1 + 1) != -1:
        raise ValueError(f'"signature":" must appear exactly once in header of {fitq_path}')
    val_pos = pos1 + len(needle)
    if hdr_text[val_pos : val_pos + 64] != sig:
        raise ValueError(f"Header signature span mismatch in {fitq_path}")
    masked = hdr_text[:val_pos] + ("0" * 64) + hdr_text[val_pos + 64 :]
    computed_sig = hashlib.sha256(masked.encode("utf-8")).hexdigest()
    if computed_sig != sig:
        raise ValueError(f"meta.signature mismatch in {fitq_path}: expected {sig}, got {computed_sig}")

    # 2. Verify meta.weights_sha256 over raw tensor_sha256 + tensors spans
    meta_raw = extract_raw_object_field(hdr_text, "meta")
    tsha_raw = extract_raw_object_field(meta_raw, "tensor_sha256")
    tensors_raw = extract_raw_object_field(hdr_text, "tensors")
    w_payload = f'{{"tensor_sha256":{tsha_raw},"tensors":{tensors_raw}}}'.encode("utf-8")
    computed_wsha = hashlib.sha256(w_payload).hexdigest()
    if computed_wsha != wsha:
        raise ValueError(f"meta.weights_sha256 mismatch in {fitq_path}: expected {wsha}, got {computed_wsha}")

    # 3. Verify meta.source_files when present
    source_files = meta.get("source_files")
    checked_sources = 0
    if isinstance(source_files, dict) and source_files:
        for rel_name, info in source_files.items():
            fp = folder / rel_name
            if not fp.is_file():
                raise FileNotFoundError(f"Missing source file {fp} listed in meta.source_files")
            exp_bytes = info.get("bytes")
            exp_sha = info.get("sha256")
            if not isinstance(exp_bytes, int) or not is_hex64(exp_sha):
                raise ValueError(f"Malformed meta.source_files entry for {rel_name!r}")
            actual_bytes = fp.stat().st_size
            if actual_bytes != exp_bytes:
                raise ValueError(f"Size mismatch for {fp}: expected {exp_bytes}, got {actual_bytes}")
            actual_sha = sha256_file(fp)
            if actual_sha != exp_sha:
                raise ValueError(f"SHA-256 mismatch for {fp}: expected {exp_sha}, got {actual_sha}")
            checked_sources += 1

    # 4. Optional full payload SHA-256 check against sidecar
    payload_sha = None
    if verify_payload_sha256:
        payload_sha = verify_sidecar_sha256(fitq_path)

    print(
        f"  [OK] {fitq_path.name}: signature={sig[:12]}... weights_sha256={wsha[:12]}... "
        f"tensors={len(hdr['tensors'])} source_files_verified={checked_sources}"
        + (f" payload_sha256={payload_sha[:12]}..." if payload_sha else "")
    )
    return {"path": fitq_path, "hdr": hdr}


def verify_pairing(main_dir: Path, main_hdr: dict[str, Any], drafter_dir: Path, drafter_hdr: dict[str, Any]) -> None:
    m_meta = main_hdr["meta"]
    d_meta = drafter_hdr["meta"]

    m_model = m_meta.get("model") or {}
    d_draft = d_meta.get("drafter") or {}
    d_target = d_draft.get("target") or {}
    d_source = d_draft.get("source") or {}

    m_type = m_model.get("model_type")
    m_cfg_sha = m_model.get("config_sha256")
    d_tgt_type = d_target.get("model_type")
    d_tgt_cfg_sha = d_target.get("config_sha256")
    d_tgt_wsha = d_target.get("weights_sha256")
    d_src_cfg_sha = d_source.get("config_sha256")

    if not m_type or m_type != d_tgt_type:
        raise ValueError(f"model_type mismatch: main={m_type!r} vs drafter.target={d_tgt_type!r}")
    if not is_hex64(m_cfg_sha) or m_cfg_sha != d_tgt_cfg_sha:
        raise ValueError(
            f"config_sha256 pairing mismatch: main={m_cfg_sha!r} vs drafter.target={d_tgt_cfg_sha!r}"
        )
    if d_tgt_wsha is not None and d_tgt_wsha != m_meta["weights_sha256"]:
        raise ValueError(
            f"weights_sha256 pairing mismatch: main={m_meta['weights_sha256']} vs drafter.target={d_tgt_wsha}"
        )

    # Verify config.json files on disk match header hashes
    m_cfg_path = main_dir / "config.json"
    if not m_cfg_path.is_file():
        raise FileNotFoundError(f"Missing {m_cfg_path}")
    actual_m_cfg_sha = sha256_file(m_cfg_path)
    if actual_m_cfg_sha != m_cfg_sha:
        raise ValueError(f"main/config.json SHA-256 mismatch: expected {m_cfg_sha}, got {actual_m_cfg_sha}")

    d_cfg_path = drafter_dir / "config.json"
    if not d_cfg_path.is_file():
        raise FileNotFoundError(f"Missing {d_cfg_path}")
    actual_d_cfg_sha = sha256_file(d_cfg_path)
    if is_hex64(d_src_cfg_sha) and actual_d_cfg_sha != d_src_cfg_sha:
        raise ValueError(
            f"drafter/config.json SHA-256 mismatch: expected {d_src_cfg_sha}, got {actual_d_cfg_sha}"
        )

    print(
        f"  [OK] Pairing verified: model_type={m_type} "
        f"config_sha256={m_cfg_sha} (drafter linear={d_draft.get('linear')})"
    )


def download_repo(repo_id: str, local_dir: Path, ignore_patterns: list[str] | None, token: str | None) -> None:
    from huggingface_hub import snapshot_download

    print(f"Downloading {repo_id} -> {local_dir} ...", flush=True)
    local_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(local_dir),
        ignore_patterns=ignore_patterns,
        max_workers=8,
        token=token,
    )


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Download and verify Muse-Glimmer-1.5 FITQ checkpoints for glimmer-hip."
    )
    ap.add_argument("--out-dir", type=Path, default=Path("models"), help="Destination models root directory")
    ap.add_argument("--main-repo", default=DEFAULT_MAIN_REPO, help="Hugging Face repo ID for main model")
    ap.add_argument("--drafter-repo", default=DEFAULT_DRAFTER_REPO, help="Hugging Face repo ID for DFlash-2 drafter")
    ap.add_argument("--oracle", action="store_true", help="Include golden_oracle/ BF16 reference tensors")
    ap.add_argument("--verify-only", action="store_true", help="Skip downloading and only verify local packages")
    ap.add_argument(
        "--verify-payload-sha256",
        action="store_true",
        help="Also compute full streaming SHA-256 over model.fitq and drafter.fitq",
    )
    ap.add_argument("--token", default=None, help="Optional HF token (defaults to HF_TOKEN env var if set)")
    args = ap.parse_args()

    token = args.token or os.environ.get("HF_TOKEN") or None
    main_dir = args.out_dir / args.main_repo.split("/")[-1]
    drafter_dir = args.out_dir / args.drafter_repo.split("/")[-1]

    if not args.verify_only:
        ignore_main = None if args.oracle else ["golden_oracle/*"]
        download_repo(args.main_repo, main_dir, ignore_patterns=ignore_main, token=token)
        download_repo(args.drafter_repo, drafter_dir, ignore_patterns=None, token=token)

    print(f"Verifying main package in {main_dir}...")
    main_info = verify_fitq_package(main_dir, verify_payload_sha256=args.verify_payload_sha256)

    print(f"Verifying drafter package in {drafter_dir}...")
    drafter_info = verify_fitq_package(drafter_dir, verify_payload_sha256=args.verify_payload_sha256)

    print("Verifying main <-> drafter pairing...")
    verify_pairing(main_dir, main_info["hdr"], drafter_dir, drafter_info["hdr"])

    if args.oracle:
        oracle_dir = main_dir / "golden_oracle"
        required_oracles = (
            "reference_tensors.safetensors",
            "quantized_fitq_tensors.safetensors",
            "vision_reference.safetensors",
        )
        missing = [name for name in required_oracles if not (oracle_dir / name).is_file()]
        if missing:
            print(
                f"WARNING: --oracle specified but missing under {oracle_dir}: {', '.join(missing)}",
                file=sys.stderr,
            )
            return 1
        top_link = Path("golden_oracle")
        target = oracle_dir.resolve()
        if top_link.is_symlink():
            if top_link.resolve() != target:
                top_link.unlink()
                top_link.symlink_to(target)
                print(f"  [OK] Updated symlink {top_link} -> {target}")
        elif not top_link.exists():
            top_link.symlink_to(target)
            print(f"  [OK] Created symlink {top_link} -> {target}")
        print(f"  [OK] Oracle bundle verified in {oracle_dir} ({len(required_oracles)} safetensors)")

    print("\nAll FITQ integrity and pairing checks PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
