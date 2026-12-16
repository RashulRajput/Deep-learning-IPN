"""Apply the 0.1 mL gas-volume floor and prepare the Radiomics 12 inputs."""
from pathlib import Path
import json
import runpy
import shutil

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
FINAL = PROJECT / 'FINAL RADIOMICS'
ENDPOINT = 'culture_or_automated_gas_0p1ml'
MIN_TOTAL_ML = 0.1


def main():
    inputs = ROOT / 'inputs'
    inputs.mkdir(exist_ok=True)
    config = runpy.run_path(str(PROJECT / 'Radiomics3' / 'gas_detector' / 'config.py'))
    source = FINAL / 'inputs' / 'endpoint_audit.csv'
    audit = pd.read_csv(source).set_index('case_id', verify_integrity=True)
    gas = pd.read_csv(PROJECT / 'results' / 'gas_model' / 'gas_features.csv').set_index(
        'case_id', verify_integrity=True).loc[audit.index]
    assert len(audit) == 139 and audit.split.value_counts().to_dict() == {'train_cv': 95, 'locked_test': 44}
    assert audit.culture.isin([0, 1]).all()
    assert audit.automated_gas.isin([0, 1]).all()
    assert audit.automated_gas.eq(gas.gas_present).all()
    assert audit.gas_volume_ml.eq(gas.gas_volume_ml).all()
    assert gas.gas_volume_ml.ge(0).all()
    assert audit.automated_gas.eq(gas.gas_volume_ml.ge(config['MIN_GAS_MM3'] / 1000)).all()
    assert audit.culture_or_automated_gas.eq((audit.culture.eq(1) | audit.automated_gas.eq(1)).astype(int)).all()

    audit = audit.rename(columns={'automated_gas': 'previous_automated_gas',
                                 'culture_or_automated_gas': 'previous_culture_or_automated_gas'})
    audit['automated_gas_0p1ml'] = gas.gas_volume_ml.ge(MIN_TOTAL_ML).astype(int)
    audit[ENDPOINT] = (audit.culture.eq(1) | audit.automated_gas_0p1ml.eq(1)).astype(int)
    audit['gas_flag_changed'] = audit.previous_automated_gas.ne(audit.automated_gas_0p1ml)
    audit['outcome_changed'] = audit.previous_culture_or_automated_gas.ne(audit[ENDPOINT])
    original = pd.read_excel(PROJECT / 'data' / 'culture_inp.xlsx', sheet_name='Sheet1', usecols=['CODE', 'Culture'])
    original = original.set_index('CODE', verify_integrity=True).loc[audit.index, 'Culture']
    assert original.isin([0, 1]).all() and original.eq(audit.earlier_workbook_culture).all()
    audit['original_culture'] = original.astype(int)
    audit['original_culture_or_gas_0p01ml'] = (original.eq(1) | audit.previous_automated_gas.eq(1)).astype(int)
    audit['original_culture_or_gas_0p1ml'] = (original.eq(1) | audit.automated_gas_0p1ml.eq(1)).astype(int)
    audit['original_culture_composite_changed'] = audit.original_culture_or_gas_0p01ml.ne(audit.original_culture_or_gas_0p1ml)
    audit['strict_gas_matches_original_culture'] = audit.automated_gas_0p1ml.eq(original)
    study = ['split', 'original_culture', 'culture', 'gas_volume_ml', 'gas_interior_volume_ml',
             'previous_automated_gas', 'automated_gas_0p1ml', 'strict_gas_matches_original_culture',
             'original_culture_or_gas_0p01ml', 'original_culture_or_gas_0p1ml', 'original_culture_composite_changed']
    audit[study].sort_index().to_csv(inputs / 'gas_against_original_culture.csv')
    audit.loc[audit.culture.ne(original), study].sort_index().to_csv(inputs / 'culture_source_conflicts.csv')
    agreement = audit.groupby(['split', 'original_culture', 'previous_automated_gas', 'automated_gas_0p1ml']).size()
    agreement.rename('cases').to_csv(inputs / 'gas_culture_cross_tab_counts.csv')
    audit.sort_index().to_csv(inputs / 'endpoint_audit.csv')
    audit.loc[audit.gas_flag_changed, ['split', 'culture', 'gas_volume_ml', 'gas_interior_volume_ml',
              'previous_automated_gas', 'automated_gas_0p1ml', 'previous_culture_or_automated_gas',
              ENDPOINT, 'outcome_changed']].sort_index().to_csv(inputs / 'gas_flags_changed.csv')
    counts = (audit.groupby('split')[['previous_automated_gas', 'automated_gas_0p1ml',
               'previous_culture_or_automated_gas', ENDPOINT, 'gas_flag_changed', 'outcome_changed']]
              .sum().join(audit.groupby('split').size().rename('n_cases')))
    counts.to_csv(inputs / 'counts_by_split.csv')
    settings = {
        'source_settings': 'Radiomics3/gas_detector/config.py',
        'gas_measurements': 'results/gas_model/gas_features.csv',
        'original_culture_source': 'data/culture_inp.xlsx, Sheet1, Culture',
        'original_endpoint_audit': str(source.relative_to(PROJECT)),
        'radiomic_inputs': 'FINAL RADIOMICS/features/yao924_features.csv',
        'hu_candidates_strictly_below': config['GAS_HU'],
        'minimum_connected_pocket_mm3': config['MIN_BUBBLE_MM3'],
        'old_minimum_total_mm3': config['MIN_GAS_MM3'],
        'minimum_total_mm3': 1000 * MIN_TOTAL_ML,
        'minimum_total_ml': MIN_TOTAL_ML,
        'interior_measurement_mm': config['ERODE_MM'],
        'conditional_hu_offset_subtracted': config['HU_OFFSET'],
        'body_mask_applied': True,
        'roi_label': 1,
        'connectivity': 26,
        'threshold_reason': 'Use the previously defined 0.1 mL boundary for tiny flags. The cutoff was fixed before model refitting.',
    }
    (inputs / 'gas_settings.json').write_text(json.dumps(settings, indent=2) + '\n')
    shutil.copyfile(FINAL / 'features' / 'yao924_features.csv', inputs / 'yao924_features.csv')
    print(counts.to_string())
    print('Changed composite outcomes:', ', '.join(audit.index[audit.outcome_changed]))


if __name__ == '__main__':
    main()
