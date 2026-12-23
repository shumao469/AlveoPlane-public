"""Resolve a G01 input by an explicit, SHA-bound source geometry revision."""
from pathlib import Path
import hashlib

def resolve_verified_volume(case_id,contract):
    if not str(case_id).startswith('G01_'):raise ValueError('This engineering revision permits G01 only')
    if contract.get('schema')!='G01_verified_source_geometry_v1' or not contract.get('all_33_header_audits_complete'):raise ValueError('Incomplete source geometry revision')
    matches=[x for x in contract['cases'] if x['case_id']==case_id]
    if len(matches)!=1:raise ValueError('Case absent or ambiguous in the revision')
    record=matches[0];p=Path(record['image_path'])
    if not p.is_file():raise FileNotFoundError(p)
    if hashlib.sha256(p.read_bytes()).hexdigest()!=record['image_sha256']:raise ValueError('Verified input image SHA256 mismatch')
    return p,record
