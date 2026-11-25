#!/usr/bin/env python3
"""OPTIONAL: create LOCAL-ONLY, blinded human annotation sheets containing excerpts.

Requires explicit --create-private-excerpts. Contains copyrighted text; never upload
those private annotation sheets. Does not expose model scores, Fresh/Rotten labels,
critic names, film titles or source review IDs to coders. No network activity.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
from pathlib import Path
import re
import sys


def digest_file(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--create-private-excerpts',action='store_true',help='Explicitly create local-only excerpt sheets')
    args=p.parse_args(argv)
    if not args.create_private_excerpts:
        p.error('Creation is opt-in: add --create-private-excerpts')
    try:
        import pyarrow.parquet as pq
        root=args.root.resolve()
        spec=json.loads((root/'config/phase6s_v03_validation_spec.json').read_text(encoding='utf-8'))
        report=json.loads((root/spec['outputs']['report_directory']/'report.json').read_text(encoding='utf-8'))
        if report['status']!='PASS_V03_VALIDATION_AND_BLIND_SAMPLE':
            raise ValueError('v0.3 report not passed')
        registry=root/spec['outputs']['sample_registry_parquet']
        if digest_file(registry)!=report['output_sha256']['sample_registry']:
            raise ValueError('Registry changed since v0.3 freeze')
        tbl=pq.read_table(registry,columns=['annotation_id','review_key_sha256','double_code'])
        registry_rows=tbl.to_pylist()
        key_to_id={r['review_key_sha256']:r['annotation_id'] for r in registry_rows}
        double_coded={r['annotation_id'] for r in registry_rows if r['double_code']}
        if len(key_to_id)!=len(registry_rows): raise ValueError('Duplicate registry keys')
        source=root/'data/raw/rotten_tomatoes_movie_reviews.csv'
        if digest_file(source)!=spec['v02_report_pins']['review_archive_sha256']:
            raise ValueError('Raw review CSV source hash changed')
        found={}
        with source.open('r',encoding='utf-8-sig',errors='replace',newline='') as fh:
            reader=csv.DictReader(fh)
            for r in reader:
                rid=r['reviewId'].strip()
                if not rid:
                    continue
                key=hashlib.sha256(rid.encode('utf-8')).hexdigest()
                if key not in key_to_id:
                    continue
                cleaned=re.sub(r'\s+',' ',html.unescape(r['reviewText']).replace('\xa0',' ')).strip()
                if not cleaned:
                    raise ValueError('Selected review has no text')
                annotation_id=key_to_id[key]
                if annotation_id in found and found[annotation_id]!=cleaned:
                    raise ValueError('Conflicting duplicate text in selected reviews')
                found[annotation_id]=cleaned
        if len(found)!=len(registry_rows):
            raise ValueError(f'Missing selected excerpts: expected {len(registry_rows)}, found {len(found)}')
        # Ranking independent of annotation ID grouping and model labels.
        shuffled=sorted(found,key=lambda a:hashlib.sha256(('blind-order-v03:'+a).encode()).digest())
        private=root/'data/private/phase6s_v03'
        private.mkdir(parents=True,exist_ok=True)
        for coder in ('coder_a','coder_b'):
            dst=private/f'{coder}_blinded_annotation.csv'
            if dst.exists(): raise FileExistsError(f'Private sheet already exists; will not overwrite: {dst}')
        for coder in ('coder_a','coder_b'):
            dst=private/f'{coder}_blinded_annotation.csv'
            with dst.open('w',encoding='utf-8-sig',newline='') as fh:
                fields=['annotation_id','excerpt_text','human_stance','confidence','irony_suspected','topic_negativity','uninterpretable','notes']
                w=csv.DictWriter(fh,fieldnames=fields,lineterminator='\n');w.writeheader()
                for annotation_id in shuffled:
                    if coder == 'coder_b' and annotation_id not in double_coded:
                        continue
                    w.writerow({'annotation_id':annotation_id,'excerpt_text':found[annotation_id]})
        print(f'PRIVATE LOCAL ANNOTATION SHEETS CREATED: {len(shuffled)} unique excerpts')
        print(f'Folder: {private}')
        print('Never upload or commit these sheets. Use separately for blinded coders A/B.')
        print('Coder A: 400 reviews; coder B: 80 frozen double-coded reliability reviews')
        print('human_stance: positive / negative / neutral_mixed; use uninterpretable=yes if excerpt cannot be coded')
        return 0
    except Exception as exc:
        print(f'PRIVATE SHEET CREATION FAILED: {type(exc).__name__}: {exc}',file=sys.stderr)
        return 2


if __name__=='__main__':
    raise SystemExit(main())
