"""One-command reproducibility, freeze-integrity, manifest-parity, and privacy verifier.

Runs four automated gates against the current ``gbbrpm-experiments`` checkout
without modifying any repository file:

1. Protocol freeze immutability (``scripts/build_protocol_freeze_manifest.py --verify``)
   and manifest SHA-256 verification against the frozen ``v2.0.0-protocol-freeze`` digest.
2. Full ``results/paper_v2/paper_v2_manifest.json`` inventory and SHA-256 parity
   (checking raw SHA-256 first, with exact LF/CRLF line-ending normalization
   awareness for tracked CSV/JSON text inputs).
3. Privacy guardrail confirming zero restricted DPWH FOI or Caltech private
   paths are tracked in ``git ls-files`` (or present in an unpacked tarball).
4. Full ``pytest`` automated test suite (expected ``88/88 PASS``).

Usage:
    python scripts/verify_reproduction.py
    python scripts/verify_reproduction.py --verbose
    python scripts/verify_reproduction.py --skip-pytest
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
FREEZE_MANIFEST_REL = "results/protocol_freeze/protocol_freeze_manifest_v2.0.0.json"
EXPECTED_FREEZE_MANIFEST_SHA256 = (
    "4768993e2f1b8dc6e75745d44dd8c68a92081d78e0430800f4539c4d5521e0bc"
)
PAPER_V2_MANIFEST_REL = "results/paper_v2/paper_v2_manifest.json"
TEXT_EOL_AWARE_SUFFIXES: frozenset[str] = frozenset({".csv", ".json", ".txt", ".tex"})
FORBIDDEN_RESTRICTED_PATTERNS: tuple[str, ...] = (
    "data/drainage/",
    "results/drainage/",
    "data_caltech",
    "caltech_component2_private",
    "dataset_api_credentials.json",
)


@dataclass
class GateResult:
    name: str
    passed: bool
    duration_sec: float
    detail: str
    extra_output: str = ""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_hash_eol_aware(path: Path, expected_hash: str) -> str | None:
    """Return 'raw', 'lf', 'crlf' on match, or None on mismatch."""
    raw = path.read_bytes()
    if _sha256_bytes(raw) == expected_hash:
        return "raw"
    if path.suffix.lower() not in TEXT_EOL_AWARE_SUFFIXES:
        return None
    lf_bytes = raw.replace(b"\r\n", b"\n")
    if _sha256_bytes(lf_bytes) == expected_hash:
        return "lf"
    crlf_bytes = lf_bytes.replace(b"\n", b"\r\n")
    if _sha256_bytes(crlf_bytes) == expected_hash:
        return "crlf"
    return None


def check_protocol_freeze() -> GateResult:
    t0 = time.perf_counter()
    manifest_path = REPO_ROOT / FREEZE_MANIFEST_REL
    if not manifest_path.is_file():
        return GateResult(
            name="Protocol Freeze (--verify)",
            passed=False,
            duration_sec=time.perf_counter() - t0,
            detail=f"Missing {FREEZE_MANIFEST_REL}",
        )

    manifest_sha = _sha256_file(manifest_path)
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    tracked_count = len(manifest_data.get("tracked_file_hashes", {}))

    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "build_protocol_freeze_manifest.py"),
            "--verify",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = time.perf_counter() - t0
    combined = (proc.stdout + "\n" + proc.stderr).strip()

    sha_ok = manifest_sha == EXPECTED_FREEZE_MANIFEST_SHA256
    cmd_ok = proc.returncode == 0
    passed = sha_ok and cmd_ok
    if passed:
        detail = f"{tracked_count}/{tracked_count} tracked PASS; manifest sha256={manifest_sha[:16]}..."
    else:
        reasons: list[str] = []
        if not sha_ok:
            reasons.append(
                f"manifest sha256 mismatch (got {manifest_sha}, expected {EXPECTED_FREEZE_MANIFEST_SHA256})"
            )
        if not cmd_ok:
            reasons.append(f"verify exited {proc.returncode}")
        detail = "; ".join(reasons)
    return GateResult(
        name="Protocol Freeze (--verify)",
        passed=passed,
        duration_sec=elapsed,
        detail=detail,
        extra_output=combined,
    )


def check_paper_v2_manifest() -> GateResult:
    t0 = time.perf_counter()
    manifest_path = REPO_ROOT / PAPER_V2_MANIFEST_REL
    if not manifest_path.is_file():
        return GateResult(
            name="Paper v2 Manifest Parity",
            passed=False,
            duration_sec=time.perf_counter() - t0,
            detail=f"Missing {PAPER_V2_MANIFEST_REL}",
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: list[str] = []

    pf_entry = manifest.get("protocol_freeze_manifest", {})
    pf_path = REPO_ROOT / pf_entry.get("path", "")
    if not pf_path.is_file() or _sha256_file(pf_path) != pf_entry.get("sha256"):
        errors.append("protocol_freeze_manifest hash link mismatch")

    input_hashes: dict[str, str] = manifest.get("input_sha256", {})
    raw_inputs = 0
    eol_inputs = 0
    for rel_path, expected_hash in input_hashes.items():
        abs_path = REPO_ROOT / rel_path
        if not abs_path.is_file():
            errors.append(f"missing input: {rel_path}")
            continue
        mode = _check_hash_eol_aware(abs_path, expected_hash)
        if mode == "raw":
            raw_inputs += 1
        elif mode in ("lf", "crlf"):
            eol_inputs += 1
        else:
            errors.append(f"input hash mismatch: {rel_path}")

    outputs_checked = 0
    for target_name in ("thesis", "elsevier_paper1"):
        t_data = manifest.get("targets", {}).get(target_name, {})
        for item in t_data.get("figures", []) + t_data.get("tables", []):
            rel_path = item["path"]
            abs_path = REPO_ROOT / rel_path
            outputs_checked += 1
            if not abs_path.is_file():
                errors.append(f"missing output: {rel_path}")
                continue
            if abs_path.stat().st_size != item["bytes"]:
                errors.append(f"size mismatch: {rel_path}")
                continue
            if _sha256_file(abs_path) != item["sha256"]:
                errors.append(f"output hash mismatch: {rel_path}")

    elapsed = time.perf_counter() - t0
    passed = len(errors) == 0
    if passed:
        detail = (
            f"{len(input_hashes)}/{len(input_hashes)} inputs "
            f"({raw_inputs} raw, {eol_inputs} EOL-normalized) + "
            f"{outputs_checked}/{outputs_checked} outputs exact PASS"
        )
    else:
        detail = f"{len(errors)} error(s): {errors[0]}"
    return GateResult(
        name="Paper v2 Manifest Parity",
        passed=passed,
        duration_sec=elapsed,
        detail=detail,
        extra_output="\n".join(errors),
    )


def check_privacy_guardrail() -> GateResult:
    t0 = time.perf_counter()
    git_dir = REPO_ROOT / ".git"
    if git_dir.exists():
        proc = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "ls-files"],
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
        elapsed = time.perf_counter() - t0
        if proc.returncode != 0:
            return GateResult(
                name="Privacy Guardrail (git ls-files)",
                passed=False,
                duration_sec=elapsed,
                detail=f"git ls-files failed (exit {proc.returncode})",
                extra_output=(proc.stdout + "\n" + proc.stderr).strip(),
            )
        tracked = proc.stdout.splitlines()
        violations = [
            p for p in tracked if any(pat in p for pat in FORBIDDEN_RESTRICTED_PATTERNS)
        ]
        passed = len(violations) == 0
        detail = (
            f"0 restricted files across {len(tracked)} tracked files"
            if passed
            else f"{len(violations)} restricted file(s) tracked in git"
        )
        return GateResult(
            name="Privacy Guardrail (git ls-files)",
            passed=passed,
            duration_sec=elapsed,
            detail=detail,
            extra_output="\n".join(violations),
        )

    # Non-git archive fallback (e.g., extracted Zenodo release tarball)
    violations: list[str] = []
    for path in REPO_ROOT.rglob("*"):
        rel = path.relative_to(REPO_ROOT).as_posix()
        if any(pat in rel for pat in FORBIDDEN_RESTRICTED_PATTERNS):
            violations.append(rel)
    elapsed = time.perf_counter() - t0
    passed = len(violations) == 0
    detail = (
        "0 restricted paths in archive tree (no .git)"
        if passed
        else f"{len(violations)} restricted path(s) found in archive tree"
    )
    return GateResult(
        name="Privacy Guardrail (archive scan)",
        passed=passed,
        duration_sec=elapsed,
        detail=detail,
        extra_output="\n".join(violations),
    )


def check_pytest(verbose: bool) -> GateResult:
    t0 = time.perf_counter()
    cmd = [sys.executable, "-m", "pytest", "-v" if verbose else "-q"]
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = time.perf_counter() - t0
    combined = (proc.stdout + "\n" + proc.stderr).strip()
    summary_line = ""
    for line in reversed(combined.splitlines()):
        stripped = line.strip()
        if stripped:
            summary_line = stripped
            break
    passed = proc.returncode == 0
    return GateResult(
        name="Automated Test Suite (pytest)",
        passed=passed,
        duration_sec=elapsed,
        detail=summary_line or f"pytest exited {proc.returncode}",
        extra_output=combined,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify GBBRPM v2.0.0 protocol freeze, paper_v2 manifest parity, privacy, and pytest."
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print full subcommand outputs and run pytest with -v.",
    )
    parser.add_argument(
        "--skip-pytest",
        action="store_true",
        help="Skip pytest and run only freeze, manifest, and privacy checks.",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    results: list[GateResult] = [
        check_protocol_freeze(),
        check_paper_v2_manifest(),
        check_privacy_guardrail(),
    ]
    if not args.skip_pytest:
        results.append(check_pytest(verbose=args.verbose))

    total_sec = time.perf_counter() - t_start
    all_passed = all(r.passed for r in results)

    print("=" * 78)
    print("GBBRPM Reproducibility & Protocol-Freeze Verification Summary")
    print("=" * 78)
    for res in results:
        status = "PASS" if res.passed else "FAIL"
        print(f"[{status}] {res.name:<34} ({res.duration_sec:5.2f}s)  {res.detail}")
        if (args.verbose or not res.passed) and res.extra_output:
            for line in res.extra_output.splitlines():
                print(f"       {line}")
    print("-" * 78)
    overall = "PASS" if all_passed else "FAIL"
    print(f"OVERALL VERDICT: [{overall}] ({sum(r.passed for r in results)}/{len(results)} gates passed in {total_sec:.2f}s)")
    print("=" * 78)
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
