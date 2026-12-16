"""Settings. Edit only this file if your paths differ."""
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT / "data"                      # searched recursively for IPN_PGI_*.nii.gz
CULTURE_FILE = DATA_DIR / "culture_inp.xlsx"
RADIOMICS_CSV = PROJECT / "pyradiomics_features_all.csv"
OUT = PROJECT / "results" / "gas_model"

# Gas definition (fix these BEFORE looking at model results)
GAS_HU = -200            # voxels below this inside the mask are gas candidates
MIN_BUBBLE_MM3 = 5.0     # smaller specks are treated as noise
MIN_GAS_MM3 = 10.0       # total volume needed to call a case "gas present"
ERODE_MM = 3.0           # "interior" gas lies deeper than this from the mask edge
HU_OFFSET = 3024  # Applied only when an image has no negative values

SEED = 42
N_PERM = 500
INCLUDE_REVIEW_CASES = False
