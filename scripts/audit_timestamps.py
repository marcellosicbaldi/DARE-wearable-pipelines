#!/usr/bin/env python3
"""Bounded acquisition-time audit; all output goes to a new directory."""
from pathlib import Path
from datetime import datetime, timezone
import csv, json, struct, sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from avro.datafile import DataFileReader
from avro.io import DatumReader
import argparse
parser=argparse.ArgumentParser(description="Read-only bounded audit of Empatica acquisition anchors, silver metadata and OMX headers.")
parser.add_argument("--bronze-root",type=Path,required=True)
parser.add_argument("--silver-root",type=Path,required=True)
parser.add_argument("--output",type=Path,required=True)
parser.add_argument("--participants",nargs="*")
args=parser.parse_args()
bronze,silver_root,out=args.bronze_root.expanduser(),args.silver_root.expanduser(),args.output.expanduser()
out.mkdir(parents=True,exist_ok=False)
rows=[]; anchors=[]; omx=[]
for i,subject in enumerate(sorted(p for p in bronze.iterdir() if p.is_dir() and not p.name.startswith('.'))):
    if args.participants and subject.name not in args.participants: continue
    for visit in sorted(subject.glob('T*')):
        files=sorted((visit/'Empatica/raw_data/v6').glob('*.avro'))
        silver=silver_root/subject.name/visit.name/'Empatica'
        for stream in ('acc','ppg','temp'):
            path=silver/f'{stream}.parquet'
            if not path.exists(): continue
            try:
                pf=pq.ParquetFile(path); meta=json.loads(pf.schema_arrow.metadata[b'pandas']); idx=meta['index_columns'][0]
                column=pf.schema_arrow.get_field_index(idx); stats=[pf.metadata.row_group(g).column(column).statistics for g in range(pf.num_row_groups)]
                rows.append(dict(participant=subject.name,visit=visit.name,stream=stream,source=str(path),bytes=path.stat().st_size,mtime_ns=path.stat().st_mtime_ns,rows=pf.metadata.num_rows,row_groups=pf.num_row_groups,timestamp_type=str(pf.schema_arrow.field(idx).type),min=str(min(s.min for s in stats if s and s.has_min_max)),max=str(max(s.max for s in stats if s and s.has_min_max)),raw_files=len(files)))
            except Exception as e: rows.append(dict(participant=subject.name,visit=visit.name,stream=stream,error=str(e)))
        for file in list(dict.fromkeys(files[:1]+files[-1:])):
            try:
                with file.open('rb') as src,DataFileReader(src,DatumReader()) as reader: r=next(reader)
                for name in ('accelerometer','bvp','temperature'):
                    s=r['rawData'].get(name,{}); fs=s.get('samplingFrequency',0); count=len(s.get('x',s.get('values',[])))
                    if not fs or not count: continue
                    start=pd.Timestamp(s['timestampStart'],unit='us',tz='UTC'); stop=start+pd.Timedelta(seconds=count/fs)
                    offsets={int(start.tz_convert('Europe/Rome').utcoffset().total_seconds()),int(stop.tz_convert('Europe/Rome').utcoffset().total_seconds())}
                    anchors.append(dict(participant=subject.name,visit=visit.name,source=str(file),stream=name,utc_start=str(start),utc_stop=str(stop),native_fs=fs,count=count,file_offset=r['timezone'],rome_offsets=str(sorted(offsets)),offset_mismatch=r['timezone'] not in offsets,bytes=file.stat().st_size,mtime_ns=file.stat().st_mtime_ns))
            except Exception as e: anchors.append(dict(participant=subject.name,visit=visit.name,source=str(file),error=str(e)))
        for path in (visit/'McRoberts').glob('*.OMX'):
            with path.open('rb') as f:
                h=f.read(512)
                packets=path.stat().st_size//512
                sample=[]
                for position in sorted(set([1,2,3,packets//2,packets-4,packets-3,packets-2,packets-1])):
                    f.seek(position*512); p=f.read(512)
                    if len(p)==512 and p[0:1]==b'd' and p[1:2] in (b'a',b'g'):
                        sample.append(dict(packet=position,stream=p[1:2].decode(),sequence=struct.unpack_from('<I',p,4)[0],packed_time=struct.unpack_from('<I',p,8)[0],fraction=struct.unpack_from('<H',p,12)[0],offset=struct.unpack_from('<h',p,14)[0],rate=struct.unpack_from('<H',p,16)[0],modifier=struct.unpack_from('<b',p,18)[0],count=struct.unpack_from('<H',p,22)[0],checksum_valid=int(np.frombuffer(p,dtype='<u2').sum())%65536==0))
            omx.append(dict(participant=subject.name,visit=visit.name,source=str(path),bytes=path.stat().st_size,mtime_ns=path.stat().st_mtime_ns,header_type=h[:2].decode(errors='replace'),comment=h[4:132].rstrip(b'\0').decode(errors='replace'),metadata_nonzero=any(h[318:510]),aux_nonzero=any(h[180:196]),sampled_packets=sample,absolute_clock_basis='unresolved_no_timezone_in_examined_metadata'))
    if i%10==0:
        print('audited directories',i+1,flush=True)
for name,data in [('silver_metadata',rows),('empatica_raw_anchors',anchors),('mcroberts_headers',omx)]:
    (out/(name+'.json')).write_text(json.dumps(data,indent=2,default=str))
summary=dict(created_utc=datetime.now(timezone.utc).isoformat(),scope='All discoverable bronze participant/visit directories, all three silver metadata tables, first/last AVRO anchors per recording, bounded OMX packet/header samples. No exhaustive waveform or packet scan.',silver_tables=len(rows),raw_anchor_rows=len(anchors),omx_files=len(omx),raw_file_offset_mismatches=sum(bool(r.get('offset_mismatch')) for r in anchors),source_access='read_only; metadata/anchor sampling is not a full waveform or full packet audit')
(out/'summary.json').write_text(json.dumps(summary,indent=2))
print(summary,flush=True)
