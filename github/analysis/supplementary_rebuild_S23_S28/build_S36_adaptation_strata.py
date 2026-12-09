"""Build S36: LINCS per-drug scores stratified by adaptation-holdout membership.

Inputs (both shipped in the snapshot):
  github/docs/prior_details/TableS22_strict_two_sided_absent_per_drug.csv
      one row per evaluation drug: holdout flag, identical-fingerprint flag, and the
      per-drug Pearson correlation of the fixed beta-trained predictions against
      beta2020 and dcic2021 on the 978-gene and 12,328-gene axes.
  provenance/drug_holdout_beta2020.json
      the recipe that defined the adaptation holdout (seed 0, last 10% of the
      vocabulary); it records how the split was drawn, not a drug list.

Output:
  zenodo/supplementary/S30_lincs_adaptation_overlap_strata.csv

The table corresponds to Supplementary Table S30 in the submitted manuscript.
Columns: drug, stratum, no_identical_fingerprint_in_adaptation_training,
pcc_beta2020_978, pcc_dcic2021_978, difference_978, pcc_beta2020_12328,
pcc_dcic2021_12328, difference_12328.  Differences are beta2020 minus dcic2021
per drug, on the same drug.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "github" / "docs" / "prior_details" / "TableS22_strict_two_sided_absent_per_drug.csv"
HOLD = ROOT / "provenance" / "drug_holdout_beta2020.json"
OUT = ROOT / "zenodo" / "supplementary" / "S30_lincs_adaptation_overlap_strata.csv"

df = pd.read_csv(SRC)

recipe = json.loads(HOLD.read_text(encoding="utf-8"))
if recipe.get("split_unit") != "drug":
    raise SystemExit("unexpected split unit in provenance")

flag = df["in_frozen_holdout"].astype(int)
if len(df) != 2037 or int(flag.sum()) != 192:
    raise SystemExit("unexpected row or holdout count: %d rows, %d held out" % (len(df), int(flag.sum())))

out = pd.DataFrame({
    "drug": df["drug"],
    "stratum": np.where(flag == 1, "adaptation_holdout", "adaptation_training"),
    "no_identical_fingerprint_in_adaptation_training": (1 - df["fp_duplicate_in_train"].astype(int)),
    "pcc_beta2020_978": df["pcc_A_beta2020_978"].round(6),
    "pcc_dcic2021_978": df["pcc_B_dcic2021_978"].round(6),
    "difference_978": (df["pcc_A_beta2020_978"] - df["pcc_B_dcic2021_978"]).round(6),
    "pcc_beta2020_12328": df["pcc_A_beta2020_12328"].round(6),
    "pcc_dcic2021_12328": df["pcc_B_dcic2021_12328"].round(6),
    "difference_12328": (df["pcc_A_beta2020_12328"] - df["pcc_B_dcic2021_12328"]).round(6),
})
out.to_csv(OUT, index=False)

ho = out[out.stratum == "adaptation_holdout"]
clean = ho[ho.no_identical_fingerprint_in_adaptation_training == 1]
tr = out[out.stratum == "adaptation_training"]
print("rows", len(out), "| holdout", len(ho), "| fingerprint-clean", len(clean))
print("mean difference (978): all %.4f | training %.4f | holdout %.4f | clean %.4f"
      % (out.difference_978.mean(), tr.difference_978.mean(),
         ho.difference_978.mean(), clean.difference_978.mean()))
print("wrote", OUT.relative_to(ROOT))
