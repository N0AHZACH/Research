"""Standalone, regex-light checks for the COMPILE_INSTRUCTIONS.md quick-validation section.

The COMPILE_INSTRUCTIONS.md spec is:
- input{tables/ count == 9
- includegraphics count == 6
- every referenced table fragment exists under paper/preprint/tables/
- every referenced figure pdf exists under figures/preprint/
- every cited bib key exists in refs.bib
- (engine-dependent) no undefined refs, no overfull hbox > 20pt — NOT run here (no LaTeX engine)

Run from new/, stdlib only.
"""
from __future__ import annotations
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TEX = ROOT / "paper" / "preprint" / "main.tex"
BIB = ROOT / "paper" / "preprint" / "refs.bib"
FIGS = ROOT / "figures" / "preprint"
TABLES = ROOT / "paper" / "preprint" / "tables"


def input_tables(text: str) -> list[str]:
    """Filenames in \\input{tables/...} directives, in order."""
    out: list[str] = []
    for m in re.finditer(r"\\input\s*\{([^}]+)\}", text):
        val = m.group(1).strip()
        if val.startswith("tables/"):
            out.append(val.removeprefix("tables/"))
    return out


def includegraphics_files(text: str) -> list[str]:
    """Bare filenames inside \\includegraphics[...]{...}.
    Robust: take the last {...} segment on each includegraphics line."""
    out: list[str] = []
    for line in text.splitlines():
        if "\\includegraphics" not in line:
            continue
        idx = line.rfind("{")
        if idx == -1:
            continue
        rest = line[idx + 1 :]
        end = rest.find("}")
        if end == -1:
            continue
        out.append(rest[: end].strip())
    return out


def includegraphics_count(text: str) -> int:
    return sum(1 for line in text.splitlines() if "\\includegraphics" in line)


def cited_keys(text: str) -> set[str]:
    keys: set[str] = set()
    for m in re.finditer(r"\\cite(?:\[[^\]]*\])?\s*\{([^}]+)\}", text):
        for k in m.group(1).split(","):
            k = k.strip()
            if k:
                keys.add(k)
    return keys


def bib_keys(bib_text: str) -> set[str]:
    out: set[str] = set()
    for m in re.finditer(r"^\s*@[A-Za-z]+\s*\{\s*([^,\s]+)", bib_text, re.M):
        out.add(m.group(1).strip())
    return out


def main() -> None:
    tex = TEX.read_text(encoding="utf-8")
    bib = BIB.read_text(encoding="utf-8")

    tables_needed = input_tables(tex)
    figs_needed = includegraphics_files(tex)
    cites = cited_keys(tex)
    bibset = bib_keys(bib)

    print(f"input{{tables/...}} directives : {len(tables_needed)} (expect 9)")
    missing_tables: list[str] = []
    for t in tables_needed:
        p = TABLES / f"{t}.tex"
        status = "ok" if p.exists() else "MISSING"
        print(f"  {status:8s} tables/{t}.tex")
        if not p.exists():
            missing_tables.append(t)
    print(f"missing tables: {missing_tables if missing_tables else 'NONE'}")

    print()
    n_fig_lines = includegraphics_count(tex)
    print(f"\\includegraphics lines        : {n_fig_lines} (expect 6)")
    print(f"figure filenames extracted   : {len(figs_needed)}")
    print(f"unique figure filenames      : {sorted(set(figs_needed))}")
    missing_figs = sorted({f for f in figs_needed if not (FIGS / (f + '.pdf')).exists()})
    print(f"missing figures: {missing_figs if missing_figs else 'NONE'}")

    print()
    print(f"unique cited keys            : {len(cites)}")
    missing_cites = sorted(c for c in cites if c and c not in bibset)
    print(f"missing cited bib keys       : {missing_cites if missing_cites else 'NONE'}")

    print()
    print("Engine-dependent checks NOT run here (no LaTeX engine):")
    print("  - bibtex pass / undefined references (check main.blg for 'undefined')")
    print(r"  - overfull hboxes > 20pt (check main.log for 'Overfull \hbox')")
    print("Compile path: MiKTeX locally (COMPILE_INSTRUCTIONS.md Option A) or Overleaf (Option B).")


if __name__ == "__main__":
    main()
