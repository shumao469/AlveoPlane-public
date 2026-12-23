"""Source-chain facts, never infer pixel correctness from equal shape or headers."""
from .strict_oof_runtime import UnconfirmedLineage,file_sha

def verify_copy_bytes(record,eligible_keys):
    key=(record['case_id'],int(record['tooth_fdi']))
    if key not in eligible_keys or not key[0].startswith('G01_'):raise UnconfirmedLineage('Outside frozen G01 whitelist')
    current=file_sha(record['sample_path']);source=file_sha(record['source_path'])
    if current!=record['sample_sha256'] or source!=record['source_sha256']:raise UnconfirmedLineage('Current/source cache SHA mismatch')
    return {'case_id':key[0],'tooth_fdi':key[1],'copy_index':int(record['copy_index']),
        'current_cache_sha256':current,'source_cache_sha256':source,'byte_equal':current==source,
        'historical_pixel_source_verified':False,'historical_OOF_verified':False,
        'corrected_source_pixel_correspondence':'STALE_OR_UNVERIFIED_G01_027' if key[0]=='G01_027' else 'UNCONFIRMED'}

def validate_correspondence_receipt(receipt,*,expected_source_sha,expected_cache_sha,expected_transform_sha):
    for key,value in [('source_sha256',expected_source_sha),('cache_sha256',expected_cache_sha),('transform_sha256',expected_transform_sha)]:
        if receipt.get(key)!=value:raise UnconfirmedLineage('Pixel/source receipt mismatch: '+key)
    if receipt.get('evidence_kind')!='SYNTHETIC_TEST_ONLY':raise UnconfirmedLineage('No real historical pixel receipt is admitted by this test API')
    return {'synthetic_correspondence_pass':True,'actual_pixel_correspondence_verified':False,'clinical_admission':False}
