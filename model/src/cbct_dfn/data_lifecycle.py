"""Apply explicit data lifecycle restrictions before constructing a Dataset."""
from __future__ import annotations
import pandas as pd

def restrict_manifest(frame: pd.DataFrame, policy: dict, *, purpose: str):
    if 'case_id' not in frame:raise ValueError('case_id required; do not guess identity from file names')
    if purpose not in {'inventory','G01_engineering','training','formal_external_evaluation'}:raise ValueError('Unsupported purpose')
    if purpose=='training' and not policy.get('training_globally_authorized',False):raise ValueError('Training is not authorized')
    if purpose=='formal_external_evaluation' and not policy.get('formal_external_evaluation_admitted',False):raise ValueError('Formal external evaluation is blocked')
    frame=frame.copy();ids=frame.case_id.astype(str);deleted=ids.isin(policy['removed_cases'])
    quarantined=ids.isin(policy['identity_quarantine_cases']+policy.get('other_cohort_quarantine',[]))
    rejected=frame[deleted|quarantined].copy();rejected['lifecycle_reason']=['deleted_confirmed_duplicate' if x else 'quarantine_identity_unresolved' for x in deleted[deleted|quarantined]]
    admitted=frame[~(deleted|quarantined)].copy()
    if purpose=='G01_engineering' and not admitted.case_id.astype(str).str.startswith('G01_').all():raise ValueError('G01-only engineering cannot include another cohort')
    if purpose=='inventory':admitted['evaluation_admitted']=False
    return admitted,rejected
