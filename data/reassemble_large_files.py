#!/usr/bin/env python3
"""Reassemble large input/output artifacts from GitHub-friendly file parts.
Uses only the Python standard library. Do not upload the reassembled DATA.xlsx via the browser (it exceeds 25 MiB).
"""
from pathlib import Path
import hashlib
root=Path(__file__).resolve().parent.parent

def reassemble_excel():
    parts=sorted((root/'data').glob('DATA.xlsx.part[0-9][0-9]'))
    if not parts: raise SystemExit('Missing data/DATA.xlsx.partXX files')
    dst=root/'data'/'DATA.xlsx'
    with dst.open('wb') as out:
        for p in parts:
            with p.open('rb') as inp:
                while True:
                    block=inp.read(1024*1024)
                    if not block: break
                    out.write(block)
    return dst

def reassemble_oof():
    folder=root/'result'/'CV10_PerOutput'
    parts=sorted(folder.glob('OOF_Predictions_part[0-9][0-9].csv'))
    if not parts: raise SystemExit('Missing OOF_Predictions_partXX.csv files')
    dst=folder/'OOF_Predictions.csv'
    with dst.open('wb') as out:
        for ix,p in enumerate(parts):
            with p.open('rb') as inp:
                if ix: inp.readline() # duplicate header from parts 2+
                while True:
                    block=inp.read(1024*1024)
                    if not block: break
                    out.write(block)
    return dst

if __name__=='__main__':
    targets=[(reassemble_excel(),'DATA_XLSX'),(reassemble_oof(),'OOF_CSV')]
    expected={}
    for row in (root/'SHA256_LARGE_FILES.txt').read_text(encoding='utf-8').splitlines():
        key,sha=row.split('  ',1);expected[key]=sha
    for path,key in targets:
        sha=hashlib.sha256(path.read_bytes()).hexdigest()
        status='MATCH' if sha==expected[key] else 'MISMATCH'
        print(f'{status} | {path.relative_to(root)} | {path.stat().st_size} bytes | sha256={sha}')
        if status!='MATCH': raise SystemExit('Checksum failure: please re-download missing/damaged parts')
