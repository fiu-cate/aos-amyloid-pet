"""Prints the remaining facts the reviewer replies need. Aggregate output only."""
import sys, platform
import numpy as np, pandas as pd, sklearn
MOMENTS_CSV = "2_modular_wide.csv"
MERGED_CSV = "4_Merged_All_NWSI_Data.csv"
print("Python", platform.python_version(), "| scikit-learn", sklearn.__version__, "| numpy", np.__version__, "| pandas", pd.__version__)
m = pd.read_csv(MERGED_CSV, low_memory=False)
m["PETDate"] = pd.to_datetime(m["PETDate"], errors="coerce")
pt = pd.to_numeric(m.get("PTAU_217_CONCNTRTN"), errors="coerce")
sub = m[pt.notna()].drop_duplicates(subset=["Subject_ID", "PETDate"])
print("Rows with pTau217:", len(sub))
for c in ("PTAU_217_ASSAY", "PTAU_217_ASSAY_LOT", "PET_TRACER", "PET_MNFCTR"):
    if c in m:
        print(f"\n{c} (rows with pTau217):"); print(sub[c].fillna("missing").astype(str).value_counts().to_string())
    else:
        print(f"\n{c}: column not in {MERGED_CSV}")
if "DRAW_DATE" in m:
    gap = (pd.to_datetime(sub["DRAW_DATE"], errors="coerce") - sub["PETDate"]).dt.days
    g = gap.dropna()
    print(f"\nBlood draw minus PET date, days (n={len(g)}): median {g.median():.0f}, IQR {g.quantile(.25):.0f} to {g.quantile(.75):.0f}, "
          f"absolute median {g.abs().median():.0f}, within 1 year: {(g.abs() <= 365).sum()}")
else:
    print("\nDRAW_DATE: column not in", MERGED_CSV)
for c in ("PET_RES_I", "PET_RES_J", "PET_RES_K", "FL_PET_REG_DAYS"):
    print(c, "present" if c in m else "absent")
d = pd.read_csv(MOMENTS_CSV, nrows=5, low_memory=False)
print("\nMoment columns stored as:", d[[c for c in d.columns if c.endswith("_S3")][:3]].dtypes.to_dict())
print("Example S3 value (digits stored):", d[[c for c in d.columns if c.endswith("_S3")][0]].iloc[0])
