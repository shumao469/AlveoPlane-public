"""Actual conditional G01 ROI pixel witnesses and immutable training-data admission."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
import SimpleITK as sitk
from .strict_oof_runtime import file_sha,UnconfirmedLineage
from .cache_receipt_contract import digest,require

def pixel_sha(array):return hashlib.sha256(np.ascontiguousarray(array,dtype='<f4').tobytes(order='C')).hexdigest()

def target_digest(payload):
    return digest({k:{'shape':list(v.shape),'dtype':str(v.dtype),'sha256':hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()} for k,v in sorted(payload.items()) if k!='image'})

def roi_geometry(center):
    center=np.asarray(center,dtype=np.float64)
    require(center.shape==(3,) and np.isfinite(center).all(),'Invalid frozen ROI center')
    return {'size_xyz':[80,80,112],'spacing_xyz_mm':[.3,.3,.3],'direction':np.eye(3).ravel().tolist(),
        'center_lps_mm':center.tolist(),'origin_lps_mm':(center-(np.array([80,80,112])-1)*.3/2).tolist(),'axis_order':'CZYX'}

def independent_roi(image,center,background):
    """Direct locked resample and normalization; does not call prepare_tooth_roi."""
    g=roi_geometry(center)
    roi=sitk.Resample(image,g['size_xyz'],sitk.Transform(3,sitk.sitkIdentity),sitk.sitkLinear,
        g['origin_lps_mm'],g['spacing_xyz_mm'],g['direction'],float(background),image.GetPixelID())
    a=sitk.GetArrayFromImage(roi).astype(np.float32)
    finite=a[np.isfinite(a)];require(finite.size==a.size,'Nonfinite source ROI')
    lo,hi=np.percentile(finite,[.5,99.5])
    if hi<=lo:hi=lo+1.
    clipped=np.clip(a,lo,hi)
    return ((clipped-lo)/(hi-lo)).astype(np.float32)[None]

def read_payload(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}

class ActualConditionalCacheStore:
    def __init__(self,*,manifest_path,manifest_sha256,catalog_path,catalog_sha256,execution_path,execution_sha256,
        eligible_keys,casefold,protocol_sha256,source_locks):
        for p,h in [(manifest_path,manifest_sha256),(catalog_path,catalog_sha256),(execution_path,execution_sha256)]:require(file_sha(p)==h,'Actual-data admission file SHA mismatch')
        for p,h in source_locks.items():require(file_sha(p)==h,'Bound backend source changed')
        self.source_locks=source_locks;self.manifest_path=Path(manifest_path);self.manifest_sha256=manifest_sha256
        self.catalog_path=Path(catalog_path);self.catalog_sha256=catalog_sha256;self.execution_path=Path(execution_path);self.execution_sha256=execution_sha256
        self.catalog=json.loads(self.catalog_path.read_text());self.execution=json.loads(self.execution_path.read_text())
        require(self.execution['protocol_sha256']==protocol_sha256 and self.execution['evidence_kind']=='ACTUAL_DOCUMENTED','Unbound actual pixel execution')
        self.trusted=set(self.execution['pixel_witness_sha256']);self.eligible=set(eligible_keys);self.casefold=casefold
        with self.manifest_path.open(encoding='utf-8-sig') as f:self.rows=list(csv.DictReader(f))
        expected={(c,t,i) for c,t in self.eligible for i in [0,1]};self.index={(r['case_id'],int(r['tooth_fdi']),int(r['copy_index'])):r for r in self.rows}
        require(len(self.rows)==782 and len(self.eligible)==391 and set(self.index)==expected,'Actual data must preserve391teeth/782copies')
        for key,r in self.index.items():
            require(int(r['fold'])==casefold[key[0]] and r['d_known_mask']==r['f_known_mask']=='1','Actual-data fold/known-task mismatch')
            self.verify_descriptor(r)

    def verify_source_locks(self):
        for p,h in self.source_locks.items():require(file_sha(p)==h,'Bound backend source changed')

    def verify_descriptor(self,row):
        r=self.catalog['receipts'][row['receipt_sha256']];wkey=r['pixel_witness_sha256']
        require(digest(r)==row['receipt_sha256'] and wkey in self.trusted and wkey in self.catalog['witnesses'],'Untrusted actual replay receipt')
        w=self.catalog['witnesses'][wkey];require(digest(w)==wkey,'Pixel witness digest mismatch')
        require(digest(r['geometry'])==row['geometry_sha256'],'Actual ROI geometry descriptor mismatch')
        require(r['evidence_kind']==w['evidence_kind']=='ACTUAL_DOCUMENTED' and w['method']=='FULL_ARRAY_CANONICAL_REPLAY','Synthetic/sample-only proof cannot admit actual pixels')
        identity=[row['case_id'],int(row['tooth_fdi']),int(row['copy_index']),'E2E']
        for k,expected in [('identity',identity),('cache_sha256',row['sample_sha256']),('pixel_sha256',row['pixel_sha256']),
            ('source_volume_sha256',row['source_volume_sha256']),('geometry_sha256',row['geometry_sha256']),('target_payload_sha256',row['target_payload_sha256'])]:
            require(r[k]==expected and w[k]==expected,'Actual replay/manifest binding mismatch: '+k)
        source=self.execution['source_volumes'][row['case_id']]
        require(source['sha256_before']==source['sha256_after']==row['source_volume_sha256'],'Incorrect or changing corrected source volume')
        require(w['shape']==[1,112,80,80] and w['dtype']=='<f4' and w['memory_order']=='C' and w['axis_order']=='CZYX','Actual replay array schema mismatch')
        require(w['inspected_voxels']==112*80*80 and w['producer_pixel_sha256']==w['reference_pixel_sha256']==w['pixel_sha256'],'Incomplete/unequal full pixel replay')
        require(r['producer_sha256']==w['producer_sha256']==self.execution['producer_sha256'] and r['config_sha256']==w['config_sha256']==self.execution['config_sha256'],'Actual producer/config binding mismatch')
        require(w['clinical_anatomy_certified'] is False and w['historical_OOF_certified'] is False,'Pixel evidence cannot certify clinical/OOF facts')
        return r,w

    def load(self,row):
        self.verify_descriptor(row);require(file_sha(row['sample_path'])==row['sample_sha256'],'Actual cache changed before load')
        payload=read_payload(row['sample_path']);image=payload['image']
        require(image.shape==(1,112,80,80) and image.dtype==np.float32 and np.isfinite(image).all(),'Actual image schema/finite failure')
        require(pixel_sha(image)==row['pixel_sha256'] and target_digest(payload)==row['target_payload_sha256'],'Actual pixel/target payload changed')
        require(digest(roi_geometry(payload['roi_center_lps_mm']))==row['geometry_sha256'],'Loaded ROI center/frame differs from replay')
        require(file_sha(row['sample_path'])==row['sample_sha256'],'Actual cache changed during load')
        for key in ['l_mask','p_mask','d_endpoint_mask','f_endpoint_mask']:require(float(payload[key])==float(row[key]),'Actual endpoint mask changed')
        for key in ['d_positive','f_positive']:require(float(payload[key]) in [0.,1.],'Known task class must be binary')
        return payload

    def training_rows(self,fold):return [r for r in self.rows if int(r['fold'])!=fold]

    def validate_train_index(self,path,fold):
        with Path(path).open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
        require(rows==self.training_rows(fold),'Train-only index differs from exact own-case admitted data')
        require(all(self.casefold[r['case_id']]!=fold and (r['case_id'],int(r['tooth_fdi'])) in self.eligible for r in rows),'Heldout or excluded sample in training loader')
        return rows
