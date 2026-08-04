#!/usr/bin/env python
# features/osf_mil.py — Team Narnia, canonical OSF-MIL model components.
#
# SINGLE SOURCE OF TRUTH for the fine-tuned OSF multiple-instance-learning
# model, referenced by all of:
#   team_code.py                      (submission: train/load/run)
#   tools/finetune_osf_mil.py         (offline training)
#   tools/evaluate_osf_ft.py          (clean held-out re-eval)
# so the architecture can never silently diverge between how the model is
# TRAINED and how it's SERVED (same shared-module discipline as
# features/pipeline.py's build_logreg_pipeline, which exists precisely because
# a hand-copied duplicate once let the validation harness and submission drift
# apart — see that file's header).
#
# torch is imported LAZILY inside functions on purpose: this module must be
# importable in a torch-free environment (the Entry-8 logreg submission never
# installs torch), and features/__init__.py must NOT import this module at top
# level, so importing `features` stays torch-free.

import json
import os
import re
import shutil
import numpy as np

from helper_code import (
    HEADERS, PHYSIOLOGICAL_DATA_SUBFOLDER, ALGORITHMIC_ANNOTATIONS_SUBFOLDER,
)
from features.embedding_extraction import build_osf_epoch_tensor

EMBED_DIM = 768
# Baked OSF-Base vit_base construction metadata (from osf_backbone.pth's
# 'metadata', confirmed 2026-08-02). The fine-tuned checkpoint (osf_ft.pt)
# already carries the COMPLETE backbone state_dict (all 150 tensors), so the
# backbone .pth is redundant in the SERVE path — its weights were loaded then
# immediately overwritten by the ft weights. We construct the architecture from
# these integers instead of shipping the .pth, which removes ~325 MB from the
# submission (only osf_ft.pt needs Git LFS; no second large file, no download).
OSF_VIT_BASE_META = dict(num_leads=12, seq_len=1920, patch_size_time=64,
                         lead_wise=1, patch_size_ch=4)
FINAL_NORM_STEMS = ('norm', 'fc_norm', 'ln_f', 'head_norm')
_BLOCK_RE = re.compile(r'(?:^|\.)blocks?\.?(\d+)\.')


# ── Architecture (must stay identical between train and serve) ───────────────
def build_mil_head(torch):
    """Ilse et al. 2018 gated-attention MIL pooling + classifier.
    H: [B, K, D] bag of epoch embeddings -> logits [B, 2], attn [B, K]."""
    nn = torch.nn

    class GatedAttentionMIL(nn.Module):
        def __init__(self, dim=EMBED_DIM, att_dim=128, n_classes=2, dropout=0.5):
            super().__init__()
            self.V = nn.Linear(dim, att_dim)
            self.U = nn.Linear(dim, att_dim)
            self.w = nn.Linear(att_dim, 1)
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, n_classes))

        def forward(self, H):
            a = self.w(torch.tanh(self.V(H)) * torch.sigmoid(self.U(H)))
            a = torch.softmax(a, dim=1)
            z = (a * H).sum(dim=1)
            return self.head(z), a.squeeze(-1)

    return GatedAttentionMIL


def _block_index(name):
    m = _BLOCK_RE.search(name)
    return int(m.group(1)) if m else None


def apply_conservative_unfreeze(backbone, n_last_blocks=1, unfreeze_final_norm=True,
                                 verbose=False):
    """Freeze the whole ViT, then unfreeze ONLY the last n transformer blocks
    and the final TOP-LEVEL norm. Robust to 'block<i>.' (OSF vit1d_cls) and
    'blocks.<i>.' (timm-style). Top-level-norm match only (name stem in
    FINAL_NORM_STEMS) so per-block norms are NOT swept in. The frozen lower
    stack retains no activations (autograd keeps them only from the first
    trainable op up), so 'last block only' is both least-overfit and
    cheapest-memory. Returns the unfrozen parameter names."""
    for p in backbone.parameters():
        p.requires_grad = False
    idxs = {_block_index(n) for n, _ in backbone.named_parameters()}
    idxs.discard(None)
    if not idxs:
        raise RuntimeError(
            "No transformer-block params found (tried 'block<i>.' and "
            "'blocks.<i>.'). Inspect backbone.named_parameters() and adjust "
            "_BLOCK_RE.")
    max_b = max(idxs)
    targets = set(range(max_b - n_last_blocks + 1, max_b + 1))
    unfrozen = []
    for name, p in backbone.named_parameters():
        k = _block_index(name)
        if (k is not None and k in targets) or (
                unfreeze_final_norm and k is None
                and name.split('.')[0] in FINAL_NORM_STEMS):
            p.requires_grad = True
            unfrozen.append(name)
    if verbose:
        n_tr = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
        n_tot = sum(p.numel() for p in backbone.parameters())
        print(f'  Unfroze {len(unfrozen)} tensors (last {n_last_blocks} block(s) '
              f'{sorted(targets)} + top-level norm): {100*n_tr/n_tot:.2f}% '
              f'trainable ({n_tr:,}/{n_tot:,})')
        for nm in unfrozen:
            print(f'      {nm}')
    return unfrozen


def build_backbone(torch, osf_repo_path):
    """Construct an (uninitialised) vit_base from baked OSF_VIT_BASE_META. Needs
    ONLY the OSF code package on osf_repo_path — NOT the backbone .pth, because
    the fine-tuned checkpoint carries the full backbone weights and overwrites
    these anyway. Used by the SERVE path (load_osf_mil_model)."""
    import sys
    if osf_repo_path and osf_repo_path not in sys.path:
        sys.path.insert(0, osf_repo_path)
    from osf.backbone.vit1d_cls import vit_base
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    m = OSF_VIT_BASE_META
    backbone = vit_base(num_leads=m['num_leads'], seq_len=m['seq_len'],
                        patch_size=m['patch_size_time'], lead_wise=m['lead_wise'],
                        patch_size_ch=m['patch_size_ch'])
    backbone.to(device)
    return backbone, device


def load_backbone(torch, osf_repo_path, checkpoint_path):
    """Construct vit_base AND load the OSF PRETRAINED weights from the backbone
    .pth. Used for TRAINING (tools/finetune_osf_mil.py), which must start from
    the pretrained representation. Serving uses build_backbone instead."""
    backbone, device = build_backbone(torch, osf_repo_path)
    payload = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    backbone.load_state_dict(payload['state_dict'])
    backbone.to(device)
    return backbone, device


def encode_bag(torch, backbone, x, use_fp16=True):
    """x: [B, K, 12, 1920] -> per-epoch CLS [B, K, 768]."""
    B, K = x.shape[0], x.shape[1]
    flat = x.reshape(B * K, x.shape[2], x.shape[3])
    amp = use_fp16 and flat.is_cuda
    with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=amp):
        cls, _ = backbone.forward_encoding(flat, return_sequence=False)
    return cls.float().reshape(B, K, EMBED_DIM)


# ── Submission-facing helpers (train_model / load_model / run_model use these)─
def package_checkpoint(bundled_ft_ckpt, model_folder, config):
    """Ship-weights train_model: copy the offline-fine-tuned checkpoint into
    model_folder and write the config load_model needs. config must carry
    osf_repo_path, unfreeze_last_blocks, threshold, max_epochs."""
    os.makedirs(model_folder, exist_ok=True)
    if not os.path.exists(bundled_ft_ckpt):
        raise FileNotFoundError(
            f'Bundled fine-tuned checkpoint not found at {bundled_ft_ckpt}. '
            f'Fine-tune with tools/finetune_osf_mil.py and place it there.')
    shutil.copyfile(bundled_ft_ckpt, os.path.join(model_folder, 'osf_ft.pt'))
    with open(os.path.join(model_folder, 'osf_ft_config.json'), 'w') as f:
        json.dump(config, f)


def load_osf_mil_model(model_folder, verbose=False):
    """Rebuild the architecture and load the fine-tuned weights from
    model_folder (osf_ft.pt + osf_ft_config.json). Returns the serving dict."""
    import torch
    cfg = {}
    cfg_path = os.path.join(model_folder, 'osf_ft_config.json')
    if os.path.exists(cfg_path):
        cfg = json.load(open(cfg_path))
    backbone, device = build_backbone(torch, cfg['osf_repo_path'])
    apply_conservative_unfreeze(backbone, cfg.get('unfreeze_last_blocks', 1))
    mil = build_mil_head(torch)().to(device)
    ck = torch.load(os.path.join(model_folder, 'osf_ft.pt'),
                    map_location=device, weights_only=False)
    backbone.load_state_dict(ck['backbone'])
    mil.load_state_dict(ck['mil'])
    backbone.eval(); mil.eval()
    # Per-record diagnostic log (2026-08-03, post-submission-2374 troubleshooting).
    # Written into model_folder (writable/persistent across load_model ->
    # run_model calls within one process) so a poor scored result is
    # diagnosable from missing_channels/approximated_channels/exception
    # counts, not re-guessed from the aggregate metric alone. Never raises;
    # if the file can't be opened, diagnostics are silently disabled and
    # inference proceeds unaffected.
    diag_log_path = os.path.join(model_folder, 'osf_diagnostics.jsonl')
    try:
        open(diag_log_path, 'w').close()
    except Exception:
        diag_log_path = None
    if verbose:
        print(f'Loaded fine-tuned OSF-MIL model (device {device}).')
    return {'backbone': backbone, 'mil': mil, 'device': device,
            'threshold': cfg.get('threshold', 0.5),
            'max_epochs': cfg.get('max_epochs', 128),
            'diag_log_path': diag_log_path}


def _diag_append(diag_log_path, patient_id, site_id, status, **extra):
    """Append one diagnostic line. Never raises — a diagnostics failure must
    never affect inference or the returned prediction."""
    if not diag_log_path:
        return
    try:
        rec = {'patient_id': patient_id, 'site_id': site_id, 'status': status}
        rec.update(extra)
        with open(diag_log_path, 'a') as f:
            f.write(json.dumps(rec, default=str) + '\n')
    except Exception:
        pass


def run_osf_mil_record(model, record, data_folder, verbose=False):
    """Inference for one record -> (binary_output, probability_output). Never
    raises on a bad record — a single exception can fail an entire submission;
    a failed record returns (0, 0.0) and just ranks low under AUROC.

    Logs a per-record diagnostic line (status + montage report fields) to
    model['diag_log_path'] if present — added 2026-08-03 after submission 2374
    scored near-chance (0.507 age-cond AUROC) on the real validation site
    (I0004), to make the NEXT run's failure mode (if any) diagnosable from
    missing_channels/approximated_channels/exception counts rather than
    re-guessed from the aggregate metric alone."""
    import torch
    backbone, mil, device = model['backbone'], model['mil'], model['device']
    threshold, max_epochs = model['threshold'], model['max_epochs']
    diag_log_path = model.get('diag_log_path')

    patient_id = record[HEADERS['bids_folder']]
    site_id    = record[HEADERS['site_id']]
    session_id = record[HEADERS['session_id']]
    phys_file = os.path.join(data_folder, PHYSIOLOGICAL_DATA_SUBFOLDER,
                             site_id, f'{patient_id}_ses-{session_id}.edf')
    algo_file = os.path.join(data_folder, ALGORITHMIC_ANNOTATIONS_SUBFOLDER,
                             site_id, f'{patient_id}_ses-{session_id}_caisr_annotations.edf')
    if not (os.path.exists(phys_file) and os.path.exists(algo_file)):
        _diag_append(diag_log_path, patient_id, site_id, 'missing_files')
        return 0, 0.0
    try:
        from helper_code import load_signal_data
        phys_data, phys_fs = load_signal_data(phys_file)
        algo_data, _ = load_signal_data(algo_file)
        tensor, report = build_osf_epoch_tensor(phys_data, phys_fs, algo_data,
                                                 max_epochs=max_epochs)
        del phys_data, algo_data
        if tensor is None:
            _diag_append(diag_log_path, patient_id, site_id, 'none_tensor',
                         missing_channels=report.get('missing_channels'),
                         approximated_channels=report.get('approximated_channels'),
                         implausible_channels=report.get('implausible_channels'))
            return 0, 0.0
        with torch.no_grad():
            x = torch.from_numpy(tensor[None]).float().to(device)
            logits, _ = mil(encode_bag(torch, backbone, x, use_fp16=True))
            proba = float(torch.softmax(logits, 1)[0, 1].cpu())
    except Exception as e:
        _diag_append(diag_log_path, patient_id, site_id, 'exception', error=str(e))
        if verbose:
            print(f'  ! run_model fallback for {patient_id}: {e}')
        return 0, 0.0
    _diag_append(diag_log_path, patient_id, site_id, 'ok',
                 n_epochs=int(tensor.shape[0]),
                 missing_channels=report.get('missing_channels'),
                 approximated_channels=report.get('approximated_channels'),
                 implausible_channels=report.get('implausible_channels'),
                 proba=proba)
    return int(proba > threshold), proba
