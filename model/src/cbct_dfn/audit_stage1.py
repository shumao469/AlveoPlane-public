"""Reproducible, fail-closed utilities for the frozen 2.5D stage-1 audit."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score

FDI=(11,12,13,21,22,23,31,32,33,41,42,43)
KEYS=['fold','mode','case_id','tooth_fdi']

def tooth_aggregate(frame:pd.DataFrame)->pd.DataFrame:
    required=set(KEYS+['D_true','F_true','D_pred_length_mm','F_probability'])
    if required-set(frame):raise ValueError(f'missing prediction fields {sorted(required-set(frame))}')
    if frame[KEYS].isna().any().any():raise ValueError('null identity/fold/mode')
    if not frame.tooth_fdi.isin(FDI).all():raise ValueError('non-target FDI')
    if frame.groupby('case_id')['fold'].nunique().max()!=1:raise ValueError('patient appears in multiple heldout folds')
    if 'copy_index' in frame and frame.duplicated(KEYS+['copy_index']).any():raise ValueError('duplicate input copy key')
    if 'copy_index' not in frame and frame.duplicated(KEYS).any():raise ValueError('duplicate tooth rows without copy identity')
    out=[]
    for key,g in frame.groupby(KEYS,sort=True):
        row=dict(zip(KEYS,key));row['raw_row_count']=len(g)
        for t in ['D_true','F_true','D_true_length_mm','F_true_length_mm']:
            if t not in g:continue
            vals=pd.to_numeric(g[t],errors='coerce').dropna().unique()
            if len(vals)>1:raise ValueError(f'inconsistent truth {t}: {key}')
            row[t]=vals[0] if len(vals) else np.nan
        for c in ['D_pred_length_mm','F_pred_length_mm']:
            if c in g:
                v=pd.to_numeric(g[c],errors='coerce')
                if v.isna().any() or not np.isfinite(v).all():raise ValueError(f'nonfinite geometric predictions: {key}')
                row[c]=float(v.median())
        for c in ['F_probability','D_aux_probability','P_normal_error_deg','P_offset_error_mm']:
            if c in g:
                v=pd.to_numeric(g[c],errors='coerce')
                if c in ['F_probability','D_aux_probability'] and (v.isna().any() or not np.isfinite(v).all() or not v.between(0,1).all()):raise ValueError(f'invalid probability: {key}')
                row[c]=float(v.mean())
        for c in ['D_true','F_true']:
            if row[c] not in [0,1]:raise ValueError(f'unknown truth must not become negative: {key}')
        row['D_pred']=int(row['D_pred_length_mm']>2.0);row['F_pred']=int(row['F_probability']>=0.5)
        out.append(row)
    return pd.DataFrame(out)

def primary_metrics(g:pd.DataFrame,weights=None)->dict:
    w=np.ones(len(g)) if weights is None else np.asarray(weights,float)
    if w.sum()<=0:raise ValueError('empty weighted sample')
    out={}
    for task,scorecol,threshold in [('D','D_pred_length_mm',2.0),('F','F_probability',0.5)]:
        y=g[task+'_true'].to_numpy(int);s=g[scorecol].to_numpy(float);p=s>threshold if task=='D' else s>=threshold
        tp=float(w[(y==1)&p].sum());tn=float(w[(y==0)&~p].sum());fp=float(w[(y==0)&p].sum());fn=float(w[(y==1)&~p].sum())
        m={'n':float(w.sum()),'tp':tp,'tn':tn,'fp':fp,'fn':fn,'sensitivity':tp/(tp+fn) if tp+fn else np.nan,'specificity':tn/(tn+fp) if tn+fp else np.nan,'accuracy':(tp+tn)/w.sum()}
        if w[y==1].sum()>0 and w[y==0].sum()>0:m.update(auroc=float(roc_auc_score(y,s,sample_weight=w)),auprc=float(average_precision_score(y,s,sample_weight=w)))
        else:m.update(auroc=np.nan,auprc=np.nan)
        if task=='F':m['brier']=float(np.average((s-y)**2,weights=w))
        out.update({task+'_'+k:v for k,v in m.items()})
        truecol=task+'_true_length_mm';predcol=task+'_pred_length_mm'
        if truecol in g and predcol in g:
            truth=pd.to_numeric(g[truecol],errors='coerce').to_numpy(float);pred=g[predcol].to_numpy(float)
            mask=np.isfinite(truth)&np.isfinite(pred)&((y==1) if task=='F' else True)
            denom=w[mask].sum();out[task+'_length_evaluated_n']=float(denom);out[task+'_length_mae_mm']=float(np.average(np.abs(pred[mask]-truth[mask]),weights=w[mask])) if denom else np.nan
    dp=g.D_pred_length_mm.to_numpy(float)>2;fp=g.F_probability.to_numpy(float)>=.5
    out['joint_accuracy']=float(np.average((dp==g.D_true.to_numpy(int))&(fp==g.F_true.to_numpy(int)),weights=w))
    return out

def cluster_bootstrap(g:pd.DataFrame,repetitions=2000,seed=20261020)->dict:
    patients=sorted(g.case_id.unique());index={p:i for i,p in enumerate(patients)};row_ix=np.array([index[p] for p in g.case_id]);rng=np.random.default_rng(seed);values={}
    for _ in range(repetitions):
        multiplicity=np.bincount(rng.integers(0,len(patients),len(patients)),minlength=len(patients));m=primary_metrics(g,multiplicity[row_ix])
        for k,v in m.items():
            if k.endswith(('auroc','auprc','sensitivity','specificity','accuracy','mae_mm','brier')) and np.isfinite(v):values.setdefault(k,[]).append(v)
    return {k:{'lower':float(np.quantile(v,.025)),'upper':float(np.quantile(v,.975)),'valid_replicates':len(v)} for k,v in values.items()}

def external_evaluation_admission(receipt:dict)->tuple[bool,list[str]]:
    """No model/label join is permitted until every independent prerequisite passes."""
    required=['reader_a_locked','reader_b_locked','independence_attested','adjudication_complete','clinical_schema_signed','identity_roles_cleared','frozen_prediction_hash_matches','unresolved_clinical_issues_zero']
    missing=[x for x in required if receipt.get(x) is not True]
    return not missing,missing

def auto_roi_admission(meta:dict)->tuple[bool,list[str]]:
    required=['detector_checkpoint_bound','roi_center_from_image_only','no_label_geometry_in_forward','patient_roles_checked','source_config_bound','output_is_new_run']
    missing=[x for x in required if meta.get(x) is not True]
    return not missing,missing

def signed_projection(chord,axis):
    a=np.asarray(axis,float);v=np.asarray(chord,float)
    if a.shape!=(3,) or v.shape!=(3,) or not np.isfinite(a).all() or not np.isfinite(v).all() or np.linalg.norm(a)<=0:raise ValueError('finite nonzero 3D axis and chord required')
    return float(np.dot(v,a/np.linalg.norm(a)))
