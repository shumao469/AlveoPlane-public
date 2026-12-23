"""Reconstruct a CT stack only after verifying duplicate instances and geometry.

Original files remain untouched. Identical SOP instances are ignored only when
their complete SHA256 hashes match. Conflicting instances/positions are errors.
"""
from __future__ import annotations
from pathlib import Path
import hashlib
import numpy as np
import pydicom
from cbct_dfn.dicom_io import select_primary_series,require_sitk

def verified_slice_order(files, *, header_records=None):
    paths=[Path(x) for x in files]
    if not paths:raise ValueError('No CT slice files')
    groups={};records=[];duplicates=[];series=set()
    for p in paths:
        ds=pydicom.dcmread(p,stop_before_pixels=True) if header_records is None else header_records[str(p)]
        uid=str(ds.get('SOPInstanceUID',''));sid=str(ds.get('SeriesInstanceUID',''))
        if not uid or not sid:raise ValueError('Missing SOP/Series instance UID')
        series.add(sid);groups.setdefault(uid,[]).append((p,ds))
    if len(series)!=1:raise ValueError('Mixed DICOM series')
    for uid,items in groups.items():
        if len(items)>1:
            hashes=[hashlib.sha256(p.read_bytes()).hexdigest() for p,ds in items]
            if len(set(hashes))!=1:raise ValueError('Conflicting files share a SOPInstanceUID')
            duplicates.append({'copies':len(items),'ignored_exact_copies':len(items)-1,'full_file_sha256':hashes[0]})
        p,ds=sorted(items,key=lambda x:str(x[0]))[0]
        position=np.asarray(ds.ImagePositionPatient,dtype=float);orientation=np.asarray(ds.ImageOrientationPatient,dtype=float);spacing=np.asarray(ds.PixelSpacing,dtype=float)
        if position.shape!=(3,) or orientation.shape!=(6,) or spacing.shape!=(2,) or not all(np.isfinite(v).all() for v in [position,orientation,spacing]):raise ValueError('Invalid DICOM physical geometry')
        records.append((p,position,orientation,spacing,int(ds.Rows),int(ds.Columns)))
    first=records[0];u=first[2][:3];v=first[2][3:];normal=np.cross(u,v)
    if abs(np.linalg.norm(u)-1)>1e-4 or abs(np.linalg.norm(v)-1)>1e-4 or abs(u@v)>1e-4:raise ValueError('Nonorthonormal DICOM orientation')
    normal=normal/np.linalg.norm(normal)
    for rec in records:
        if not np.allclose(rec[2],first[2],atol=1e-6,rtol=0) or not np.allclose(rec[3],first[3],atol=1e-6,rtol=0) or rec[4:]!=first[4:]:raise ValueError('Inconsistent slice orientation, spacing, or dimensions')
        if np.linalg.norm((rec[1]-first[1])-normal*((rec[1]-first[1])@normal))>1e-4:raise ValueError('In-plane drift across CT slice positions')
    ordered=sorted(records,key=lambda r:float(r[1]@normal));positions=np.array([rec[1]@normal for rec in ordered]);steps=np.diff(positions)
    if len(steps) and np.any(steps<=1e-4):raise ValueError('Different SOP instances occupy the same slice position')
    if len(steps) and not np.allclose(steps,np.median(steps),atol=1e-4,rtol=0):raise ValueError('Nonuniform slice positions require a separate reconstruction protocol')
    audit={'input_files':len(paths),'unique_instances':len(records),'ignored_exact_duplicate_files':len(paths)-len(records),'duplicate_groups':duplicates,'position_first_lps_mm':ordered[0][1].tolist(),'position_last_lps_mm':ordered[-1][1].tolist(),'orientation':first[2].tolist(),'pixel_spacing_yx_mm':first[3].tolist(),'slice_spacing_mm':float(np.median(steps)) if len(steps) else None,'uniform_position_grid':True,'original_files_modified':False,'ordering':'ascending dot(ImagePositionPatient,cross(row_direction,column_direction))'}
    return [str(rec[0]) for rec in ordered],audit

def verified_primary_series_order(directory, *, historical_series_uid):
    """Bind the historical series UID without expensive GDCM pixel inspection."""
    from concurrent.futures import ThreadPoolExecutor
    files=sorted(p for p in Path(directory).iterdir() if p.is_file() and p.suffix.lower()=='.dcm')
    def header(p):return str(p),pydicom.dcmread(p,stop_before_pixels=True)
    with ThreadPoolExecutor(max_workers=4) as pool:headers=dict(pool.map(header,files))
    selected=[p for p in files if str(headers[str(p)].get('SeriesInstanceUID',''))==str(historical_series_uid)]
    if not selected:raise ValueError('Historical primary series UID not found')
    order,audit=verified_slice_order(selected,header_records=headers)
    audit['historical_primary_series_uid_sha256']=hashlib.sha256(str(historical_series_uid).encode()).hexdigest()
    return order,audit

def read_verified_dicom_series(directory):
    files,uid=select_primary_series(directory);ordered,audit=verified_slice_order(files);require_sitk()
    # require_sitk validates availability; import the module rather than assuming its return value.
    import SimpleITK as sitk
    reader=sitk.ImageSeriesReader();reader.SetFileNames(ordered);image=reader.Execute()
    return image,audit
