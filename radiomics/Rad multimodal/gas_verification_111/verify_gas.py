import importlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import SimpleITK as sitk


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'Radiomics3' / 'gas_detector'))
detector = importlib.import_module('1_extract_gas')
OUT = ROOT / 'Rad multimodal' / 'gas_verification_111'
AUDIT = ROOT / 'Rad multimodal' / 'results' / '111_culture_or_gas' / 'cohort_audit.csv'


def measure_pair(entry):
    case_id, image, mask = entry
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    detector.save_picture = lambda *args: None
    return detector.measure(case_id, image, mask)


def main():
    audit = pd.read_csv(AUDIT).set_index('case_id', verify_integrity=True)
    pairs = detector.find_pairs(ROOT / 'data')
    if len(audit) != 111 or not set(audit.index) <= set(pairs):
        raise ValueError('Expected 111 unique cases with matching image and mask files')
    with ProcessPoolExecutor(max_workers=10) as pool:
        rows = pool.map(measure_pair, [(case_id, *pairs[case_id]) for case_id in audit.index])
        checked = []
        for index, row in enumerate(rows, start=1):
            checked.append(row)
            if index % 10 == 0 or index == len(audit):
                print(f'Checked {index}/{len(audit)} CT and mask pairs', flush=True)
    measured = pd.DataFrame(checked).set_index('case_id', verify_integrity=True).add_prefix('rerun_')
    source = pd.read_csv(ROOT / 'results' / 'gas_model' / 'gas_features.csv').set_index('case_id', verify_integrity=True)
    columns = ['gas_present', 'gas_volume_ml', 'gas_interior_volume_ml']
    comparison = (audit.join(source[columns].add_prefix('previous_'), validate='one_to_one')
                  .join(measured, validate='one_to_one'))
    comparison['flag_reproduced'] = comparison.gas_present.eq(comparison.rerun_gas_present)
    comparison['gas_volume_reproduced'] = np.isclose(
        comparison.previous_gas_volume_ml, comparison.rerun_gas_volume_ml, rtol=0, atol=1e-9)
    comparison['interior_volume_reproduced'] = np.isclose(
        comparison.previous_gas_interior_volume_ml, comparison.rerun_gas_interior_volume_ml, rtol=0, atol=1e-9)
    comparison.to_csv(OUT / 'gas_verification.csv')
    summary = comparison.groupby(['split', 'culture', 'rerun_gas_present']).size().rename('cases')
    print(summary.to_string())
    positive = comparison[comparison.rerun_gas_present.eq(1)]
    print('Rerun positive with interior signal:', positive.rerun_gas_interior_volume_ml.gt(0).sum())
    print('Rerun positive with zero interior signal:', positive.rerun_gas_interior_volume_ml.eq(0).sum())
    print(comparison[['flag_reproduced', 'gas_volume_reproduced', 'interior_volume_reproduced']].sum().to_string())


if __name__ == '__main__':
    main()
