"""Prospective refinement receipts; no historical OOF certification."""
from pathlib import Path
import hashlib
from cbct_dfn.patient_oof_provenance import bind_detector_runtime

def checkpoint_sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4<<20),b''):digest.update(block)
    return digest.hexdigest()

def require_unchanged_checkpoint(path, expected):
    if checkpoint_sha256(path)!=expected:
        raise ValueError('Initializer checkpoint changed during loading')

def bind_refined_runtime(config, *, fold, manifest_path, train_frame, validation_frame,
                         initializer_path, initializer_sha256, hardcase_path, source_paths=()):
    require_unchanged_checkpoint(initializer_path,initializer_sha256)
    result=bind_detector_runtime(config,fold=fold,manifest_path=manifest_path,
        train_frame=train_frame,validation_frame=validation_frame,source_paths=source_paths)
    receipt=result['patient_runtime_provenance']
    receipt.update(schema='refined_teacher_patient_runtime_v1',
        initialization='model_weights_only_from_checkpoint',
        initializer_checkpoint_path=str(Path(initializer_path).resolve()),
        initializer_checkpoint_sha256=initializer_sha256,
        optimizer_state_loaded=False,scheduler_state_loaded=False,
        resume_supported_by_this_entrypoint=False,
        hardcase_path=str(Path(hardcase_path).resolve()),hardcase_sha256=checkpoint_sha256(hardcase_path),
        hardcase_outer_fold_independence_verified=False,
        upstream_patient_exposure_verified=False,
        OOF_or_clinical_release_granted=False)
    receipt['source_sha256'][str(Path(__file__).resolve())]=checkpoint_sha256(__file__)
    return result
