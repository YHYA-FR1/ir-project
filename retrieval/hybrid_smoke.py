"""Smoke checks for the frozen hybrid fusion contract."""

from __future__ import annotations

import sys

from retrieval.hybrid_contract import run_hybrid_fusion_contract_checks


def main() -> int:
    results = run_hybrid_fusion_contract_checks()
    lines = ["## Hybrid Fusion Contract Smoke Report", ""]
    passed = 0
    for name, ok, detail in results:
        status = "PASS" if ok else "FAIL"
        if ok:
            passed += 1
        lines.append(f"- **{name}**: {status} — {detail}")
    lines.append("")
    lines.append(f"**Summary: {passed}/{len(results)} checks passed**")
    print("\n".join(lines))
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
