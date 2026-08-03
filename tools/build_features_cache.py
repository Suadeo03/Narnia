#!/usr/bin/env python3
"""
build_features_cache.py
Team Narnia — PhysioNet Challenge 2026

Builds the .npz feature cache that reg_sweep.py consumes via
--features-cache. Produces X (n_patients, 48), y, site, age as numpy
arrays in the exact extraction order team_code.py and loso_cv.py use:

    demo [0:10] → caisr_base [10:22] → caisr_enriched [22:33] → ratios [33:48]

This is the 48-wide PRE-AgeResidualizer vector. The AgeResidualizer step
lives inside the pipeline (features/pipeline.py) and runs at fit/predict
time — do NOT try to cache the 50-wide post-residual vector here.

Why a separate cache script instead of a --build-cache flag on reg_sweep.py:
reg_sweep.py's CLI surface (required --features-cache, sweep flags) would
conflict with a competing "build the cache" mode. Keeping them separate
avoids another version-drift surface on a file that already had one incident
(see learning_log.md, 2026-07-07 ratchet_check/reg_sweep swap entry).

Usage:
    # Build from small training set (local dev)
    python tools/build_features_cache.py \\
        --data /path/to/training_set_small \\
        --out  tools/small_features.npz

    # Build from large training set (Kaggle)
    python tools/build_features_cache.py \\
        --data /path/to/training_set_large \\
        --out  large_features.npz

Output .npz keys:
    X          — (n_patients, 48) float32, pre-AgeResidualizer feature vector
    y          — (n_patients,) int, Cognitive_Impairment label (0 or 1)
    site       — (n_patients,) str, SiteID (e.g. 'S0001', 'I0006', 'I0002')
    age        — (n_patients,) float, Age (index 0 of the demo block)
    patient_id — (n_patients,) str, BDSPPatientID (for join/audit purposes)

After building, verify it loads cleanly:
    python -c "import numpy as np; d=np.load('small_features.npz', allow_pickle=True); print(d['X'].shape, d['y'].sum())"
"""

import argparse
import os
import sys
import warnings

import numpy as np
from pathlib import Path
from tqdm import tqdm

warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from helper_code import (
    find_patients, load_demographics, load_signal_data,
    load_diagnoses, DEMOGRAPHICS_FILE,
    PHYSIOLOGICAL_DATA_SUBFOLDER,
    ALGORITHMIC_ANNOTATIONS_SUBFOLDER,
    HEADERS,
)
from features.demographic          import extract_demographic_features
from features.caisr_base           import extract_caisr_base_features
from features.caisr_enriched       import extract_caisr_enriched_features
from features.physiological_ratios import (extract_physiological_ratio_features,
                                            N_RATIO_FEATURES)
from features import (N_CAISR_BASE_FEATURES, N_CAISR_ENRICHED_FEATURES,
                      N_TOTAL_FEATURES, IDX_RATIO_END)

_N_BASE     = N_CAISR_BASE_FEATURES   # 12
_N_ENRICHED = N_CAISR_ENRICHED_FEATURES  # 11
_N_RATIO    = N_RATIO_FEATURES            # 15
_N_48       = IDX_RATIO_END               # 48 — the pre-AgeResidualizer width

# Confirmed mislabeled via large_set_label_audit.csv (2026-07-xx):
# diagnosed_too_late — the diagnosis arrived post-study, making the label
# unreliable for both training and LOSO evaluation. Excluded before
# building the cache so it can never silently contaminate reg_sweep.py
# results. If new mislabeled patients are identified, add them here and
# rebuild the cache.
KNOWN_MISLABELED_PATIENT_IDS = {'115257116'}


def build_cache(data_folder: str, verbose: bool = True):
    """
    Extracts the 48-feature vector for every labeled patient in data_folder.
    Returns (X, y, site, age, patient_ids) as numpy arrays.
    Skips patients with missing EDF files, non-0/1 labels, or that appear
    in KNOWN_MISLABELED_PATIENT_IDS.
    """
    demo_path    = os.path.join(data_folder, DEMOGRAPHICS_FILE)
    patient_list = find_patients(demo_path)

    features_list  = []
    labels_list    = []
    ages_list      = []
    sites_list     = []
    patient_ids    = []
    skipped_total  = 0
    skipped_denied = 0

    pbar = tqdm(patient_list, desc='Extracting features', unit='patient',
                disable=not verbose)

    for record in pbar:
        try:
            pid  = record[HEADERS['bids_folder']]
            site = record[HEADERS['site_id']]
            sess = record[HEADERS['session_id']]

            if verbose:
                pbar.set_postfix({'patient': pid})

            pdata   = load_demographics(demo_path, pid, sess)
            bdsp_id = str(pdata.get('BDSPPatientID', pid))

            if bdsp_id in KNOWN_MISLABELED_PATIENT_IDS:
                tqdm.write(f'  SKIP (denylist) — {bdsp_id}')
                skipped_denied += 1
                continue

            demo_f = extract_demographic_features(pdata)
            age    = float(demo_f[0])  # Age is always index 0

            phys_file = os.path.join(data_folder, PHYSIOLOGICAL_DATA_SUBFOLDER,
                                     site, f'{pid}_ses-{sess}.edf')
            if not os.path.exists(phys_file):
                skipped_total += 1
                continue
            phys_data, phys_fs = load_signal_data(phys_file)

            algo_file = os.path.join(data_folder, ALGORITHMIC_ANNOTATIONS_SUBFOLDER,
                                     site, f'{pid}_ses-{sess}_caisr_annotations.edf')
            if os.path.exists(algo_file):
                algo_data, _ = load_signal_data(algo_file)
                base_f     = extract_caisr_base_features(algo_data)
                enriched_f = extract_caisr_enriched_features(algo_data)
                ratio_f    = extract_physiological_ratio_features(
                    phys_data, phys_fs, algo_data)
                del algo_data
            else:
                base_f     = np.full(_N_BASE,     float('nan'))
                enriched_f = np.full(_N_ENRICHED, float('nan'))
                ratio_f    = np.full(_N_RATIO,    float('nan'))

            del phys_data

            label = load_diagnoses(demo_path, pid)
            if label not in (0, 1):
                skipped_total += 1
                continue

            features_list.append(np.hstack([demo_f, base_f, enriched_f, ratio_f]))
            labels_list.append(label)
            ages_list.append(age)
            sites_list.append(site)
            patient_ids.append(bdsp_id)

            del base_f, enriched_f, ratio_f

        except Exception as ex:
            tqdm.write(f'  ! Error on {pid}: {ex}')
            skipped_total += 1
            continue

    pbar.close()

    X = np.asarray(features_list, dtype=np.float32)
    assert X.shape[1] == _N_48, (
        f"Feature vector width {X.shape[1]} != expected {_N_48}. "
        f"Check extraction order matches features/__init__.py index table.")

    print(f'\nExtracted {len(labels_list)} patients '
          f'({sum(labels_list)} positive, {sum(l==0 for l in labels_list)} negative)')
    print(f'Skipped: {skipped_denied} denylist, {skipped_total} missing/unlabeled')
    print(f'Feature matrix: {X.shape}')
    for s in sorted(set(sites_list)):
        mask = [x == s for x in sites_list]
        n_pos = sum(l for l, m in zip(labels_list, mask) if m)
        print(f'  {s}: {sum(mask)} patients  ({n_pos} pos / {sum(mask)-n_pos} neg)')

    return (
        X,
        np.asarray(labels_list,  dtype=int),
        np.asarray(sites_list),
        np.asarray(ages_list,    dtype=float),
        np.asarray(patient_ids),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', required=True,
                        help='Training data folder (same path you pass to loso_cv.py --data).')
    parser.add_argument('--out', required=True,
                        help='Output .npz file path, e.g. small_features.npz.')
    parser.add_argument('--quiet', action='store_true',
                        help='Suppress per-patient tqdm progress bar.')
    args = parser.parse_args()

    out_path = Path(args.out)
    if out_path.exists():
        print(f'WARNING: {out_path} already exists — overwriting.')

    X, y, site, age, patient_ids = build_cache(args.data, verbose=not args.quiet)

    np.savez(out_path, X=X, y=y, site=site, age=age, patient_id=patient_ids)
    print(f'\nSaved to {out_path}  ({out_path.stat().st_size // 1024} KB)')
    print(f'Keys: X{X.shape}, y{y.shape}, site{site.shape}, age{age.shape}, '
          f'patient_id{patient_ids.shape}')
    print('\nVerify with:')
    print(f"  python -c \"import numpy as np; d=np.load('{out_path}', allow_pickle=True); "
          f"print(d['X'].shape, int(d['y'].sum()), 'positives')\"")


if __name__ == '__main__':
    main()
