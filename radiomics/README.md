# CT radiomics experiments

This directory contains the feature-extraction, label-audit, and model-training code for the pancreatic fluid collection study. The notebooks are source templates with their cell outputs cleared. Use them from the corresponding experiment directory after generating the private inputs and outputs below.

| Directory | Workflow |
|---|---|
| FINAL RADIOMICS | The 139-case cohort, 924-feature extraction, LASSO and Elastic Net, classifier comparisons, and clinical covariates |
| Radiomics 12 | Original-culture comparisons, gas-volume thresholds, and the held-out single-case sensitivity analysis |
| Radiomics3/gas_detector | Gas-volume measurement inside the CT masks |
| Rad multimodal/gas_verification_111 | Recompute the original automated gas measurements for the 111-case cohort |
| Radiomics 10/code | Shared classifier settings |

## Private study inputs

Run commands from the radiomics directory. The code uses the existing study layout under this directory.

- Place original CTs and segmentation masks under data/IMAGE and data/LABEL.
- The workbook joins read data/culture_inp.xlsx and FINAL RADIOMICS/inputs/culture_inp_no gas.xlsx.
- Supply the established split manifest at Radiomics 5/inputs/manifest.csv and the detector measurements at results/gas_model/gas_features.csv.
- To prepare the separate 111-case verification, supply Rad multimodal/results/111_culture_or_gas/cohort_audit.csv.
- All paths and case identifiers must agree across the private inputs. The code validates the joins before training.

Create a Python environment with the packages in requirements.txt. PyRadiomics requires a build compatible with the environment. The feature extraction uses three-dimensional masks and saves the actual installed extractor version beside the feature table.

## Run the radiomics workflows

```bash
python "FINAL RADIOMICS/code/match_workbook.py"
python "FINAL RADIOMICS/code/extract_yao924_holdout.py" \
  --manifest "FINAL RADIOMICS/inputs/extraction_manifest.csv" \
  --out "FINAL RADIOMICS/features" --split all --workers 8

python "FINAL RADIOMICS/code/train_final.py" culture_or_automated_gas \
  --out "FINAL RADIOMICS/reproductions/20261216T055905Z/culture_or_automated_gas"
python "FINAL RADIOMICS/code/train_elastic_net.py"
python "FINAL RADIOMICS/code/compare_elastic_net_classifiers.py"
python "FINAL RADIOMICS/code/train_lasso_clinical.py"
```

The follow-on scripts use the frozen LASSO baseline at the reproduction path shown above. The classifiers use feature selection and cutoff tuning inside the training split.

## Run the culture and gas-threshold audit

```bash
python "Radiomics 12/code/prepare_inputs.py"
python "Radiomics 12/code/train_radiomics12.py" original_culture
python "Radiomics 12/code/train_radiomics12.py" original_culture_or_gas_0p1ml
```

For the optional single-case sensitivity calculation, set RADIOMICS_SENSITIVITY_CASE to a held-out case ID from the private study audit before running the gas-threshold script.

```bash
python "Radiomics 12/code/gas_threshold_sensitivity.py" --prepare
python "Radiomics 12/code/gas_threshold_sensitivity.py" --train-at 4
python "Radiomics 12/code/gas_threshold_sensitivity.py" --train-at 5
python "Radiomics 12/code/gas_threshold_sensitivity.py" --summarize
python "Radiomics 12/code/build_notebook.py"
```
