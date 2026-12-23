"""Prospective run metadata; this module never trains or certifies old checkpoints."""
from pathlib import Path
from copy import deepcopy
import hashlib
import pandas as pd

def _sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def bind_detector_runtime(config, *, fold, manifest_path, train_frame, validation_frame,
                          resume_path=None, source_paths=()):
    fold=int(fold)
    if fold not in range(5):raise ValueError('Invalid runtime outer fold')
    source=pd.read_csv(manifest_path,usecols=['case_id','fold'])
    if source.case_id.isna().any() or source.fold.isna().any():raise ValueError('Missing patient/fold')
    if not source.groupby('case_id').fold.nunique().eq(1).all():raise ValueError('Patient spans folds')
    if not source.fold.isin(range(5)).all():raise ValueError('Unknown patient fold')
    expected_train=set(source.loc[source.fold!=fold,'case_id'].astype(str))
    expected_val=set(source.loc[source.fold==fold,'case_id'].astype(str))
    actual_train=set(train_frame.case_id.astype(str));actual_val=set(validation_frame.case_id.astype(str))
    if not actual_train or not actual_val:raise ValueError('Empty runtime patient partition')
    if actual_train & actual_val:raise ValueError('Training and validation patients overlap')
    if actual_train!=expected_train or actual_val!=expected_val:raise ValueError('Runtime patient sets do not match manifest split')
    if any(x.startswith('G04') for x in actual_train|actual_val):raise ValueError('G04 remains quarantined')
    result=deepcopy(config);result.setdefault('training',{})['fold']=fold
    result['patient_runtime_provenance']={
        'schema':'detector_patient_runtime_v1','outer_fold':fold,'manifest_path':str(Path(manifest_path).resolve()),
        'manifest_sha256':_sha(manifest_path),'training_cases':sorted(actual_train),'validation_cases':sorted(actual_val),
        'training_rows':len(train_frame),'validation_rows':len(validation_frame),
        'initialization':'resume' if resume_path else 'random',
        'resume_checkpoint_path':str(resume_path) if resume_path else None,
        'resume_checkpoint_sha256':_sha(resume_path) if resume_path else None,
        'source_sha256':{str(Path(p).resolve()):_sha(p) for p in [Path(__file__),*map(Path,source_paths)]},
        'checkpoint_selection':'minimum_validation_loss','validation_patients_used_for_selection':True,
        'upstream_patient_exposure_verified':False if resume_path else None,
        'OOF_or_clinical_release_granted':False}
    return result

def exclusion_status(*, training_cases=None, heldout_cases=None, patient_id,
                     checkpoint_binding_verified=False, upstream_exclusion_verified=False):
    """Report own and inherited exposure separately; names/config alone never admit."""
    if not checkpoint_binding_verified or training_cases is None or heldout_cases is None:
        return {'own_training':'unresolved','full_pipeline':'unresolved'}
    training=set(training_cases);heldout=set(heldout_cases)
    if training & heldout:return {'own_training':'conflict','full_pipeline':'conflict'}
    if patient_id in training:return {'own_training':'verified_overlap','full_pipeline':'verified_overlap'}
    if patient_id not in heldout:return {'own_training':'unresolved','full_pipeline':'unresolved'}
    return {'own_training':'verified_exclusion','full_pipeline':'verified_exclusion' if upstream_exclusion_verified else 'unresolved'}
