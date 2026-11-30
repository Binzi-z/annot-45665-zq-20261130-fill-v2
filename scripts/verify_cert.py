#!/usr/bin/env python3
"""Independent cross-program verifier for the Go audit certificates.

This script intentionally shares no code with the Go implementation. It reads
an audit report JSON file emitted by ``go run ./cmd/audit`` and re-checks
every certificate using only Python's standard library and a from-scratch
Gaussian elimination over a prime field GF(p).

Two certificate kinds are supported:

* ``linear_dependence``: sum c_i * row_i = 0, and deleting any one row
  restores full independence (a matroid circuit).
* ``determining_group``: the private block of the named rows has full column
  rank equal to the number of private columns, and deleting any one row lowers
  that rank (inclusion-minimal determining group).

Usage::

    python scripts/verify_cert.py report.json
    python scripts/verify_cert.py report.json --quiet

Exit code is 0 only when every certificate verifies.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, List, Sequence, Tuple


def mod(x: int, p: int) -> int:
    return x % p


def inv(a: int, p: int) -> int:
    a = mod(a, p)
    if a == 0:
        raise ValueError("inverse of zero")
    # Fermat's little theorem: a^(p-2) mod p.
    return pow(a, p - 2, p)


def rank(matrix: Sequence[Sequence[int]], p: int) -> int:
    """Row rank of matrix over GF(p), computed from scratch."""
    if not matrix:
        return 0
    rows = [list(r) for r in matrix]
    n_rows = len(rows)
    n_cols = len(rows[0])
    r = 0
    for c in range(n_cols):
        pivot = next((i for i in range(r, n_rows) if rows[i][c] != 0), None)
        if pivot is None:
            continue
        rows[r], rows[pivot] = rows[pivot], rows[r]
        factor = inv(rows[r][c], p)
        rows[r] = [mod(v * factor, p) for v in rows[r]]
        for i in range(n_rows):
            if i == r or rows[i][c] == 0:
                continue
            factor = mod(-rows[i][c], p)
            rows[i] = [
                mod(rows[i][j] + factor * rows[r][j], p)
                for j in range(n_cols)
            ]
        r += 1
    return r


def materialise_rows(scenario: Dict[str, Any]) -> List[List[int]]:
    """Stack the retained observation rows in certificate row-index order."""
    versions = {v["id"]: v for v in scenario["versions"]}
    rows = []
    for obs in scenario["observations"]:
        version = versions[obs["version"]]
        rows.append(version["map"][obs["index"]])
    return rows


def verify_relation(cert: Dict[str, Any], rows: List[List[int]],
                    private_cols: Sequence[int]) -> Tuple[bool, str]:
    p = cert["field"]
    idx = cert["row_indices"]
    coeffs = cert["coefficients"]
    if len(idx) < 1 or len(idx) != len(coeffs):
        return False, "malformed row/coefficient arrays"
    if len(set(idx)) != len(idx):
        return False, "duplicate row index"
    if all(c == 0 for c in coeffs):
        return False, "all-zero coefficients"
    width = len(rows[0])
    # 1. Relation substitution over every column.
    for col in range(width):
        total = 0
        for t, ri in enumerate(idx):
            total = mod(total + coeffs[t] * rows[ri][col], p)
        if total != 0:
            return False, f"relation nonzero at column {col}: got {total}"
    if any(v != 0 for v in cert.get("relation_check", [])):
        return False, "relation_check contains a nonzero entry"
    # 2. Minimality: every deletion restores independence.
    for skip in range(len(idx)):
        rest = [rows[idx[t]] for t in range(len(idx)) if t != skip]
        if rest and rank(rest, p) != len(rest):
            return False, f"not minimal after deleting position {skip}"
    # 3. Touched-private-column claim.
    want = sorted({
        pc for pc in private_cols
        if any(rows[ri][pc] != 0 for ri in idx)
    })
    if want != sorted(cert.get("touched_private_cols", [])):
        return False, "touched_private_cols mismatch"
    return True, "linear dependence relation cancels and is minimal"


def verify_rank(cert: Dict[str, Any], rows: List[List[int]],
                private_cols: Sequence[int]) -> Tuple[bool, str]:
    p = cert["field"]
    idx = cert["row_indices"]
    if not idx or len(set(idx)) != len(idx):
        return False, "empty or duplicated determining group"
    sub = [[rows[ri][c] for c in private_cols] for ri in idx]
    got = rank(sub, p)
    if got != cert["rank"]:
        return False, f"rank {cert['rank']} does not reproduce (got {got})"
    if got != len(private_cols):
        return False, f"rank {got} does not cover {len(private_cols)} private columns"
    for skip in range(len(idx)):
        rest = [
            [rows[idx[t]][c] for c in private_cols]
            for t in range(len(idx)) if t != skip
        ]
        if rest and rank(rest, p) >= got:
            return False, f"not minimal after deleting position {skip}"
    if sorted(cert.get("determined_private_cols", [])) != sorted(private_cols):
        return False, "determined_private_cols mismatch"
    return True, f"private block has full rank {got} and the group is minimal"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", help="audit report JSON emitted by cmd/audit")
    parser.add_argument("--quiet", action="store_true", help="only print failures")
    args = parser.parse_args()

    with open(args.report, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    if isinstance(payload, dict):
        payload = [payload]

    failures = 0
    checked = 0
    for ri, af in enumerate(payload):
        scenario = af["scenario"]
        if scenario.get("field", 0) < 2:
            return fail(f"report {ri}: missing/invalid field")
        rows = materialise_rows(scenario)
        private_cols = scenario["private_cols"]
        for ci, cert in enumerate(af.get("relation_certificates", [])):
            ok, msg = verify_relation(cert, rows, private_cols)
            checked += 1
            if not ok:
                failures += 1
                print(f"report {ri} relation cert {ci}: INVALID ({msg})",
                      file=sys.stderr)
            elif not args.quiet:
                print(f"report {ri} relation cert {ci}: OK ({msg})")
        for ci, cert in enumerate(af.get("rank_certificates", [])):
            ok, msg = verify_rank(cert, rows, private_cols)
            checked += 1
            if not ok:
                failures += 1
                print(f"report {ri} rank cert {ci}: INVALID ({msg})",
                      file=sys.stderr)
            elif not args.quiet:
                print(f"report {ri} rank cert {ci}: OK ({msg})")

    if failures:
        print(f"{failures} of {checked} certificates failed", file=sys.stderr)
        return 1
    print(f"all {checked} certificates verified independently")
    return 0


def fail(msg: str) -> int:
    print(msg, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
