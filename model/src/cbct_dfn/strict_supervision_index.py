"""Read-only supervision metadata; no image access or training admission."""
from pathlib import Path
import csv,math
from .strict_oof_runtime import file_sha,UnconfirmedLineage,object_sha

RAW_MASKS=('l_mask','p_mask','d_endpoint_mask','f_endpoint_mask')
class SupervisionStore:
    def __init__(self,context,*,metadata_path,metadata_sha256):
        self.context=context;self.path=Path(metadata_path);self.digest=metadata_sha256
        if file_sha(self.path)!=self.digest:raise UnconfirmedLineage('Supervision metadata SHA mismatch')
        with self.path.open(encoding='utf-8-sig') as f:self.rows=list(csv.DictReader(f))
        self.index={(r['case_id'],int(r['tooth_fdi']),int(r['copy_index'])):r for r in self.rows}
        expected={(k.split(':')[0],int(k.split(':')[1]),i) for k in context.eligible for i in [0,1]}
        if len(self.rows)!=782 or set(self.index)!=expected:raise UnconfirmedLineage('Frozen782 supervision rows/391 keys mismatch')
        for key,r in self.index.items():
            if int(r['fold'])!=context.casefold[key[0]]:raise UnconfirmedLineage('Supervision fold binding mismatch')
            if r['d_known_mask']!='1' or r['f_known_mask']!='1':raise UnconfirmedLineage('Known negative cannot become unknown from endpoint mask')
            for mask in RAW_MASKS:
                if float(r[mask]) not in (0,1):raise UnconfirmedLineage('Invalid supervision mask')

    def slots(self,node_id):
        if file_sha(self.path)!=self.digest:raise UnconfirmedLineage('Supervision source changed')
        n=self.context.node(node_id);records=[]
        for case in n['training_cases']:
            for tooth in [11,12,13,21,22,23,31,32,33,41,42,43]:
                for copy in [0,1]:
                    raw=self.index.get((case,tooth,copy));eligible=raw is not None
                    records.append({'case_id':case,'tooth_fdi':tooth,'copy_index':copy,'eligible':int(eligible),
                        'center_annotation_known_mask':int(eligible),'center_runtime_bounds_mask':'UNVERIFIED' if eligible else '0',
                        'l_mask':float(raw['l_mask']) if eligible else 0,'p_mask':float(raw['p_mask']) if eligible else 0,
                        'd_endpoint_mask':float(raw['d_endpoint_mask']) if eligible else 0,'f_endpoint_mask':float(raw['f_endpoint_mask']) if eligible else 0,
                        'd_known_mask':int(eligible),'f_known_mask':int(eligible),
                        'source_sample_sha256':raw['sample_sha256'] if eligible else '',
                        'source_role':'HISTORICAL_REFERENCE_ROI_METADATA_ONLY' if eligible else 'NO_SUPERVISION'})
        return records

    def validate_slots(self,node_id,slots):
        expected=self.slots(node_id)
        if slots!=expected:raise UnconfirmedLineage('Mask, fold, case, unknown/disputed or known-negative classification mismatch')
        return {'rows':len(slots),'eligible_copy_rows':sum(r['eligible'] for r in slots),
            'explicit_zero_supervision_rows':sum(not r['eligible'] for r in slots),
            'slot_digest':object_sha(slots),'metadata_sha256':self.digest,'actual_auto_ROI_ready':False,
            'detector_runtime_bounds_verified':False,'clinical_anchor_definition_signed':False}

    def training_rows(self,node_id):
        node=self.context.node(node_id);cases=set(node['training_cases'])
        return [{**r,'role':'train'} for r in self.rows if r['case_id'] in cases]

    def validate_training_rows(self,node_id,rows):
        if rows!=self.training_rows(node_id):raise UnconfirmedLineage('Actual training manifest differs from own frozen metadata subset')
        return {'rows':len(rows),'digest':object_sha(rows),'source_role':'HISTORICAL_REFERENCE_METADATA_ONLY_NOT_NEW_AUTO_ROI'}
