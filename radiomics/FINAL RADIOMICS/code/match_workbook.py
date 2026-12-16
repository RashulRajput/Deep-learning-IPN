"""Select the 139 workbook cases and join labels to their scan pairs."""
import hashlib
import json
from pathlib import Path

import pandas as pd


OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parent
INPUTS = OUT / 'inputs'
WORKBOOK = INPUTS / 'culture_inp_no gas.xlsx'
FILE_SHA256 = 'aece67d59a210467beb37b36c9d12a91e5f967c5a84385f765e043c490494a12'


def indexed(data):
    return data.assign(case_id=data.case_id.astype(str).str.strip().str.upper()).set_index(
        'case_id', verify_integrity=True
    )


def main():
    digest = hashlib.file_digest(WORKBOOK.open('rb'), 'sha256').hexdigest()
    if digest != FILE_SHA256:
        raise ValueError('Workbook does not match the supplied attachment')
    sheet = pd.read_excel(WORKBOOK, sheet_name='Sheet1').rename(columns={
        'CODE': 'case_id', 'Culture': 'culture', 'Unnamed: 7': 'workbook_category', 'Unnamed: 8': 'workbook_note',
    })
    master = indexed(sheet[['case_id', 'culture', 'workbook_category', 'workbook_note']])
    master['workbook_category'] = master.workbook_category.astype('string').str.strip().str.lower()
    master['selected'] = master.workbook_category.isin(['gas', 'good'])
    cohort = master.loc[master.selected].drop(columns='selected').copy()
    if cohort.workbook_category.value_counts().to_dict() != {'good': 111, 'gas': 28}:
        raise ValueError('Expected 111 good and 28 gas cases')
    if not cohort.culture.isin([0, 1]).all():
        raise ValueError('Culture outcomes must be binary')

    old = indexed(pd.read_excel(ROOT / 'data' / 'culture_inp.xlsx', usecols=['CODE', 'Culture'])
                  .rename(columns={'CODE': 'case_id', 'Culture': 'earlier_workbook_culture'}))
    detector = indexed(pd.read_csv(ROOT / 'results' / 'gas_model' / 'gas_features.csv')).rename(
        columns={'gas_present': 'automated_gas', 'flags': 'gas_detection_flags'})
    detector_columns = ['automated_gas', 'gas_volume_ml', 'gas_interior_volume_ml', 'gas_detection_flags']
    scan_index = indexed(pd.read_csv(ROOT / 'Radiomics 5' / 'inputs' / 'manifest.csv'))
    scan_columns = ['image_path', 'mask_path', 'geometry_ok', 'mask_voxel_count', 'split', 'included']
    audit = (cohort.join(old, validate='one_to_one').join(detector[detector_columns], validate='one_to_one')
             .join(scan_index[scan_columns], validate='one_to_one'))
    if not audit.automated_gas.isin([0, 1]).all() or not audit.earlier_workbook_culture.isin([0, 1]).all():
        raise ValueError('Missing or nonbinary data in joined labels')
    if (not audit.included.eq(True).all() or not audit.geometry_ok.eq(True).all()

            or not audit.split.isin(['train_cv', 'locked_test']).all()):
        raise ValueError('Missing or invalid data in joined scan manifest')
    for column in ['image_path', 'mask_path']:
        if not audit[column].map(lambda filename: Path(filename).is_file()).all():
            raise FileNotFoundError(f'Missing {column} in selected cohort')

    audit['workbook_gas'] = audit.workbook_category.eq('gas').astype(int)
    audit['culture_matches_earlier_workbook'] = audit.culture.eq(audit.earlier_workbook_culture)
    audit['gas_sources_agree'] = audit.workbook_gas.eq(audit.automated_gas)
    audit['culture_or_workbook_gas'] = (audit.culture.eq(1) | audit.workbook_gas.eq(1)).astype(int)
    audit['culture_or_automated_gas'] = (audit.culture.eq(1) | audit.automated_gas.eq(1)).astype(int)
    audit.rename(columns={'mask_voxel_count': 'previous_manifest_mask_voxel_count'}).sort_index().to_csv(INPUTS / 'endpoint_audit.csv')
    master.sort_index().to_csv(INPUTS / 'workbook_eligibility.csv')
    audit.sort_index()[scan_columns].to_csv(INPUTS / 'extraction_manifest.csv')
    keys = ['culture', 'culture_or_workbook_gas', 'culture_or_automated_gas']
    counts = (audit.melt(id_vars='split', value_vars=keys, var_name='endpoint', value_name='label')
              .groupby(['endpoint', 'split', 'label']).size().rename('cases').reset_index())
    counts.to_csv(INPUTS / 'class_counts.csv', index=False)
    provenance = {
        'attachment_sha256': digest, 'worksheet': 'Sheet1', 'matching_key': 'case_id',
        'eligibility': {'good': 111, 'gas': 28}, 'split_source': 'Radiomics 5/inputs/manifest.csv',
        'automated_gas_source': 'results/gas_model/gas_features.csv',
        'culture_source': 'Attached workbook, Sheet1, Culture column',
        'culture_disagreements': int((~audit.culture_matches_earlier_workbook).sum()),
        'gas_disagreements': int((~audit.gas_sources_agree).sum()),
    }
    (INPUTS / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(counts.to_string(index=False), flush=True)
    print(f"Culture discrepancies {provenance['culture_disagreements']}, gas discrepancies {provenance['gas_disagreements']}")


if __name__ == '__main__':
    main()
