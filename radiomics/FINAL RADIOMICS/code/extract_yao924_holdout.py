#!/usr/bin/env python3
"""Extract the 924 PyRadiomics features enumerated in Yao et al. Supplement S1."""

import argparse
import importlib.metadata
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import radiomics
from radiomics import featureextractor, imageoperations

from lbp3d_chunked import get_lbp3d_chunked


FEATURES = {
    'firstorder': '10Percentile 90Percentile Energy Entropy InterquartileRange Kurtosis Maximum Mean MeanAbsoluteDeviation Median Minimum Range RobustMeanAbsoluteDeviation RootMeanSquared Skewness TotalEnergy Uniformity Variance',
    'shape': 'Elongation Flatness LeastAxisLength MajorAxisLength Maximum2DDiameterColumn Maximum2DDiameterRow Maximum2DDiameterSlice Maximum3DDiameter MeshVolume MinorAxisLength Sphericity SurfaceArea SurfaceVolumeRatio VoxelVolume',
    'glcm': 'Autocorrelation ClusterProminence ClusterShade ClusterTendency Contrast Correlation DifferenceAverage DifferenceEntropy DifferenceVariance Id Idm Idmn Idn Imc1 Imc2 InverseVariance JointAverage JointEnergy JointEntropy MaximumProbability SumEntropy SumSquares',
    'gldm': 'DependenceEntropy DependenceNonUniformity DependenceNonUniformityNormalized DependenceVariance GrayLevelNonUniformity GrayLevelVariance HighGrayLevelEmphasis LargeDependenceEmphasis LargeDependenceHighGrayLevelEmphasis LargeDependenceLowGrayLevelEmphasis LowGrayLevelEmphasis SmallDependenceEmphasis SmallDependenceHighGrayLevelEmphasis SmallDependenceLowGrayLevelEmphasis',
    'glrlm': 'GrayLevelNonUniformity GrayLevelNonUniformityNormalized GrayLevelVariance HighGrayLevelRunEmphasis LongRunEmphasis LongRunHighGrayLevelEmphasis LongRunLowGrayLevelEmphasis LowGrayLevelRunEmphasis RunEntropy RunLengthNonUniformity RunLengthNonUniformityNormalized RunPercentage RunVariance ShortRunEmphasis ShortRunHighGrayLevelEmphasis ShortRunLowGrayLevelEmphasis',
    'glszm': 'GrayLevelNonUniformity GrayLevelNonUniformityNormalized GrayLevelVariance HighGrayLevelZoneEmphasis LargeAreaEmphasis LargeAreaHighGrayLevelEmphasis LargeAreaLowGrayLevelEmphasis LowGrayLevelZoneEmphasis SizeZoneNonUniformity SizeZoneNonUniformityNormalized SmallAreaEmphasis SmallAreaHighGrayLevelEmphasis SmallAreaLowGrayLevelEmphasis ZoneEntropy ZonePercentage ZoneVariance',
    'ngtdm': 'Busyness Coarseness Complexity Contrast Strength',
}
FEATURES = {key: names.split() for key, names in FEATURES.items()}
IMAGE_TYPES = {'Original': {}, 'Exponential': {}, 'Gradient': {}, 'Logarithm': {},
               'Square': {}, 'SquareRoot': {}, 'LoG': {'sigma': [1.0]}, 'LBP3D': {}}
SETTINGS = {'binWidth': 20, 'normalize': True, 'normalizeScale': 1,
            'resampledPixelSpacing': [3, 3, 3], 'interpolator': 'sitkNearestNeighbor',
            'force2D': False, 'label': 1}
EXPECTED = 924


def extract(row):
    case_id, image_path, mask_path = row
    imageoperations.getLBP3DImage = get_lbp3d_chunked
    ex = featureextractor.RadiomicsFeatureExtractor(**SETTINGS)
    ex.disableAllImageTypes()
    ex.enableImageTypes(**IMAGE_TYPES)
    ex.disableAllFeatures()
    ex.enableFeaturesByName(**FEATURES)
    values = ex.execute(image_path, mask_path)
    features = {}
    for name, value in values.items():
        if name.startswith('diagnostics_'):
            continue
        v = complex(value.item() if hasattr(value, 'item') else value)
        if v.imag and abs(v.imag) > 1e-10:
            raise ValueError(f'Material imaginary component for {name}')
        features[name] = v.real
    if len(features) != EXPECTED:
        raise ValueError(f'Expected {EXPECTED} features, extracted {len(features)}')
    return {'case_id': case_id, **features}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--split', choices=['all', 'train_cv', 'locked_test'], default='all')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')

    args.out.mkdir(parents=True, exist_ok=True)
    per_case = args.out / 'features_by_case'
    per_case.mkdir(exist_ok=True)
    info = {'source': 'Yao et al., supplementary Table S1',
            'PyRadiomics': radiomics.__version__, 'trimesh': importlib.metadata.version('trimesh'),
            'settings': SETTINGS, 'image_types': IMAGE_TYPES, 'feature_names': FEATURES}
    protocol = args.out / 'extraction_parameters.json'
    if protocol.exists() and json.loads(protocol.read_text()) != info:
        raise ValueError('Existing output uses a different extraction protocol')
    protocol.write_text(json.dumps(info, indent=2) + '\n')
    frame = pd.read_csv(args.manifest, dtype={'case_id': str})
    if args.split != 'all':
        frame = frame.loc[frame.split.eq(args.split)]
    frame = frame[['case_id', 'image_path', 'mask_path']]
    if frame.empty or not frame.case_id.is_unique or not frame.case_id.str.fullmatch('[A-Za-z0-9_-]+').all():
        raise ValueError('Expected unique valid train_cv case IDs')

    tasks = [tuple(row) for row in frame.itertuples(index=False, name=None)
             if not (per_case / f'{row[0]}.json').exists()]
    print(f'{len(tasks)} of {len(frame)} cases pending; {args.workers} workers', flush=True)
    failures = []
    with ProcessPoolExecutor(args.workers) as workers:
        futures = {workers.submit(extract, row): row[0] for row in tasks}
        for future in as_completed(futures):
            case_id = futures[future]
            try:
                features = future.result()
                safe = {name: value if name == 'case_id' or np.isfinite(value) else None
                        for name, value in features.items()}
                dest = per_case / f'{case_id}.json'
                tmp = dest.with_suffix('.tmp')
                tmp.write_text(json.dumps(safe, allow_nan=False))
                os.replace(tmp, dest)
                print(f'completed case={case_id} n_features={len(features) - 1}', flush=True)
            except Exception as error:
                failures.append({'case_id': case_id, 'error': f'{type(error).__name__}: {error}'})
                print(f'failed case={case_id}: {error}', flush=True)
    if failures:
        pd.DataFrame(failures).to_csv(args.out / 'extraction_failures.csv', index=False)
        raise RuntimeError(f'{len(failures)} training cases failed extraction')

    records = [json.loads((per_case / f'{case_id}.json').read_text()) for case_id in frame.case_id]
    columns = set(records[0])
    if any(set(row) != columns for row in records):
        raise RuntimeError('Extracted feature names differ across cases')
    output = pd.DataFrame(records)
    tmp = args.out / 'yao924_features.tmp'
    output.to_csv(tmp, index=False)
    os.replace(tmp, args.out / 'yao924_features.csv')
    print(f'complete: {len(output)} scans, {output.shape[1] - 1} features', flush=True)


if __name__ == '__main__':
    main()
