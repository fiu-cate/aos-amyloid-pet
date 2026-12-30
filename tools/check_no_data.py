"""Fails if the repository contains anything that looks like participant data.
Run from the repository root before every commit:  python tools/check_no_data.py
"""
import json, os, re, sys

DATA_EXT = {".csv", ".tsv", ".xlsx", ".xls", ".nii", ".gz", ".mgz", ".mgh", ".dcm", ".pkl", ".parquet"}
ID_PATTERNS = [
    re.compile(r"\b[1-9]\d0\d{3}_\d{4}-\d{2}-\d{2}"),   # ADRC-style key: 6-digit ID followed by a date
    re.compile(r"(?<![\d.])[1-9]\d0\d{3}(?![\d.])"),       # bare 6-digit ID of the same form
]
problems = []
for root, dirs, files in os.walk("."):
    dirs[:] = [d for d in dirs if d not in {".git", ".ipynb_checkpoints", "__pycache__", ".venv", "venv"}]
    for f in files:
        p = os.path.join(root, f)
        ext = os.path.splitext(f)[1].lower()
        if ext in DATA_EXT and not p.startswith("./data/README"):
            problems.append(f"{p}: data file")
            continue
        if ext not in {".py", ".ipynb", ".md", ".txt", ".json", ".cfg", ".toml", ".yml", ".yaml"}:
            continue
        text = open(p, encoding="utf-8", errors="ignore").read()
        if ext == ".ipynb":
            nb = json.loads(text)
            if any(c.get("outputs") for c in nb.get("cells", []) if c.get("cell_type") == "code"):
                problems.append(f"{p}: notebook has saved outputs (clear them before committing)")
            text = "\n".join("".join(c.get("source", [])) for c in nb.get("cells", []))
        for pat in ID_PATTERNS:
            for m in pat.finditer(text):
                line = text.count("\n", 0, m.start()) + 1
                problems.append(f"{p}:{line}: looks like a participant ID or scan key ({m.group(0)})")
if problems:
    print("Do not commit. Found:")
    print("\n".join("  " + x for x in problems))
    sys.exit(1)
print("OK: no data files, notebook outputs or participant IDs found.")
