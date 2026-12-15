"""Bounded movement comparison around explicitly selected Rome DST dates.

No calibration, nonwear, gait, sleep inference, signal interpolation or automatic
clock fitting. McRoberts uses the frozen pilot clock policy; wrist timing must
already come from AVRO acquisition anchors. Outputs are private validation data.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from dare_wearables.common.output_state import _digest, signature
from dare_wearables.common.time import TIME_POLICY, utc_index
from dare_wearables.lower_back.io.clock import resolve_recording_clock
from dare_wearables.lower_back.io.mcroberts_loader import read_dp7_as_dataframe_fast
from dare_wearables.lower_back.io.timestamp_quality import HEADER, TimestampOptions, packet_bounds


def windows_for(date, before_days=1):
    if before_days not in (1,2,3):
        raise ValueError('Choose a preceding day one to three days before DST.')
    day = pd.Timestamp(date).normalize()
    def instant(delta):
        return (day+delta).tz_localize('Europe/Rome',ambiguous='raise',nonexistent='raise').tz_convert('UTC')
    return {'night':(instant(pd.Timedelta(hours=-1)),instant(pd.Timedelta(hours=5))),
            'before':(instant(pd.Timedelta(days=-before_days,hours=8)),instant(pd.Timedelta(days=-before_days,hours=14))),
            'after':(instant(pd.Timedelta(hours=8)),instant(pd.Timedelta(hours=14)))}


def wrist_windows(path, windows):
    report_path = path.parent/'empatica_conversion.json'
    report = json.loads(report_path.read_text())
    if (report.get('time_policy') != TIME_POLICY or report.get('timestamp_convention') != 'aware_UTC'
            or report.get('file_timezone_applied') is not False
            or report.get('timestamp_basis') != 'per-stream timestampStart UTC microseconds + native samplingFrequency'
            or report.get('acceleration_units') != 'g' or report.get('acceleration_alignment') != 'native_unresampled'):
        raise ValueError('Wrist must have acquisition-anchored native acceleration in g.')
    chunks = {key:[] for key in windows}
    for batch in pq.ParquetFile(path).iter_batches(batch_size=250_000,columns=['index','x','y','z']):
        frame = batch.to_pandas(ignore_metadata=True)
        index = utc_index(frame['index'],role='wrist acquisition UTC')
        for key,(start,end) in windows.items():
            mask = (index>=start)&(index<end)
            if mask.any():
                norm = np.linalg.norm(frame.loc[mask,['x','y','z']].to_numpy(),axis=1)
                chunks[key].append(pd.Series(norm,index=index[mask],name='norm_g'))
    return {key:pd.concat(parts) for key,parts in chunks.items() if parts}, _digest(report_path)


def packet_span(path, start, end, offset):
    packets = np.memmap(path,dtype=HEADER,mode='r',shape=(path.stat().st_size//512,))
    ids = np.flatnonzero((packets['type']==b'd')&np.isin(packets['stream'],[b'a',b'g'])&(packets['count']>0))
    headers = {name:packets[name][ids].copy() for name in HEADER.names}
    first,last,fs = packet_bounds(headers)
    a,b = start.value+offset*60_000_000_000,end.value+offset*60_000_000_000
    chosen = ids[(last>=a)&(first<b)]
    if not len(chosen):
        raise ValueError('No McRoberts packets in selected interval.')
    left,right = max(0,int(chosen.min())-2),min(len(packets),int(chosen.max())+3)
    if right-left > (end-start).total_seconds()*100*2/80*1.1+1000:
        raise ValueError('Packet selection exceeds bounded window; inspect clock/restarts first.')
    return left,right


def summaries(series, start, end):
    index = utc_index(series.index)
    if not index.is_unique or not index.is_monotonic_increasing or not np.isfinite(series).all():
        raise ValueError('Native norm must be finite, increasing and unique; no sorting/repair is allowed.')
    fs = 1e9/float(np.median(np.diff(index.asi8)))
    # Complete summary-bin grids expose leading/trailing missing support too.
    # Empty bins retain NaN measurements and count=0; no samples are inserted.
    one = series.resample('1s').agg(['min','max','count']).reindex(pd.date_range(start,end,freq='s',inclusive='left'))
    ten = series.resample('10s').agg(['std','count']).reindex(pd.date_range(start,end,freq='10s',inclusive='left'))
    one['count'] = one['count'].fillna(0).astype(int)
    ten['count'] = ten['count'].fillna(0).astype(int)
    ten['adequate_support'] = ten['count'] >= .95*fs*10
    ten.loc[~ten.adequate_support,'std'] = np.nan
    return one,ten,dict(native_samples=len(series),median_cadence_hz=fs,
                        empty_seconds=int(one['count'].eq(0).sum()),
                        incomplete_10s_bins=int((~ten.adequate_support).sum()))


def lag_diagnostic(wrist,back):
    # The same complete UTC bins are used for every candidate. Diagnostic shifts
    # are never written back to signals or used to select the clock offset.
    candidates = {'wrist':wrist['std']}
    for lag in (-3600,0,3600):
        candidates[str(lag)] = back['std'].shift(freq=pd.Timedelta(seconds=lag))
    common = pd.concat(candidates,axis=1).dropna()
    rows=[]
    for lag in (-3600,0,3600):
        rho=common.wrist.corr(common[str(lag)],method='spearman') if len(common)>=30 else np.nan
        rows.append(dict(diagnostic_shift_seconds=lag,common_10s_bins=len(common),
                         spearman_rho=float(rho) if np.isfinite(rho) else None))
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot-run',required=True,type=Path)
    parser.add_argument('--wrist-root',required=True,type=Path)
    parser.add_argument('--recording',required=True,action='append',help='SUBJECT:VISIT:YYYY-MM-DD[:BEFORE_DAYS]; explicit DST date, preceding day defaults to 1')
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    if len(args.recording)>4 or len(set(args.recording))!=len(args.recording):
        parser.error('Choose at most four distinct representative recordings.')
    output=args.output.resolve()
    plan_path=args.pilot_run/'run_plan.json'
    plan=json.loads(plan_path.read_text())
    if _digest(plan_path)!=(args.pilot_run/'run_plan.sha256').read_text().strip():
        raise ValueError('Frozen pilot plan changed.')
    for protected in (args.pilot_run.resolve(),args.wrist_root.resolve(),Path(plan['config']['bronze_root']).resolve()):
        if output==protected or protected in output.parents or output in protected.parents:
            raise ValueError('Choose a new private validation root separate from inputs.')
    options=TimestampOptions.from_mapping(plan['config']['timestamps'])
    output.mkdir(parents=True,exist_ok=False)
    all_records,lag_rows=[],[]
    for selection in args.recording:
        fields=selection.split(':')
        if len(fields) not in (3,4):
            raise ValueError('Use SUBJECT:VISIT:YYYY-MM-DD[:BEFORE_DAYS].')
        subject,visit,date=fields[:3]
        before_days=int(fields[3]) if len(fields)==4 else 1
        if not subject.isdigit() or not visit.startswith('T') or not visit[1:].isdigit():
            raise ValueError('Invalid subject/visit selection.')
        item=next(r for r in plan['recordings'] if r['subject']==subject and r['visit']==visit)
        source=Path(item['source'])
        if signature({},[source])!=item['identity']:
            raise ValueError('Raw OMX stat identity changed since pilot.')
        wrist=args.wrist_root/subject/visit/'Empatica/acc.parquet'
        original={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in (source,wrist,wrist.parent/'empatica_conversion.json')}
        resolved,clock=resolve_recording_clock(source,options)
        frozen=json.loads((args.pilot_run/'silver'/subject/visit/'McRoberts/time_quality/timestamp_quality.json').read_text())
        if clock!=frozen['clock_resolution']:
            raise ValueError('Resolved clock differs from the completed pilot.')
        windows=windows_for(date,before_days)
        night_start,night_end=windows['night']
        if night_start.tz_convert('Europe/Rome').utcoffset()==night_end.tz_convert('Europe/Rome').utcoffset():
            raise ValueError('Selected Rome night does not cross a DST transition.')
        wrist_series,wrist_report_sha=wrist_windows(wrist,windows)
        if set(wrist_series)!=set(windows):
            raise ValueError('Wrist missing from at least one requested window.')
        with source.open('rb') as stream:
            settings=stream.read(512)[4:132].split(b'\0',1)[0].decode('ascii').splitlines()
        ranges={row.split(',')[0]:int(row.split(',')[3]) for row in settings if row.startswith(('A,','G,'))}
        folder=output/f'{subject}_{visit}'
        folder.mkdir()
        fig,axes=plt.subplots(2,3,figsize=(17,6.2),layout='constrained')
        records={}
        for col,key in enumerate(('before','night','after')):
            start,end=windows[key]
            left,right=packet_span(source,start,end,resolved.utc_offset_minutes)
            frame=read_dp7_as_dataframe_fast(source,acc_sens=ranges['A'],gyro_sens=ranges['G'],verbose=0,
                timestamps=options,packet_start=left,packet_limit=right-left)
            frame=frame.loc[(frame.datetime>=start)&(frame.datetime<end)]
            back_series=pd.Series(np.linalg.norm(frame[['ax','ay','az']].to_numpy(),axis=1),
                                  index=utc_index(frame.datetime),name='norm_g')
            wrist_one,wrist_ten,wrist_info=summaries(wrist_series[key],start,end)
            back_one,back_ten,back_info=summaries(back_series,start,end)
            for name,one,ten,info in [('wrist',wrist_one,wrist_ten,wrist_info),('lower_back',back_one,back_ten,back_info)]:
                one.to_parquet(folder/f'{key}_{name}_norm_1s.parquet')
                ten.to_parquet(folder/f'{key}_{name}_movement_10s.parquet')
            scores=lag_diagnostic(wrist_ten,back_ten)
            for row in scores:
                lag_rows.append(dict(subject=subject,visit=visit,window=key,**row))
            for row,(one,color,label) in enumerate(((wrist_one,'#1976a4','Wrist'),(back_one,'#be641f','Lower back'))):
                ax=axes[row,col]
                ax.fill_between(one.index,one['min'],one['max'],color=color,alpha=.85,lw=0)
                ax.plot(one.index,(one['min']+one['max'])/2,color=color,lw=.3)
                ax.set(xlim=(start,end),ylabel=f'{label} norm (g)')
                ax.xaxis.set_major_locator(mdates.HourLocator(interval=1,tz=timezone.utc))
                ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M\n%Z',tz=ZoneInfo('Europe/Rome')))
                ax.grid(alpha=.2)
                if key=='night':
                    ax.axvline(pd.Timestamp(date+'T01:00Z'),color='#555555',ls='--',lw=1)
            axes[0,col].set_title(f'{key.title()} · {start.tz_convert("Europe/Rome"):%d %b %Y}')
            axes[1,col].set_xlabel('Europe/Rome labels; horizontal distance is elapsed UTC time')
            records[key]=dict(utc_start=start.isoformat(),utc_end=end.isoformat(),elapsed_hours=(end-start).total_seconds()/3600,
                packet_start=left,packet_stop=right,wrist=wrist_info,lower_back=back_info,
                alignment=frame.attrs.get('timestamp_quality',{}).get('alignment'),lag_diagnostic=scores)
            print(f'Compared {subject}/{visit} {key}',flush=True)
        fig.suptitle(f'{subject} · wrist acquisition UTC vs McRoberts setup-fixed clock\nNative norm range per second; gravity retained; no calibration or interpolation',fontsize=12)
        fig.savefig(folder/'acceleration_norm_comparison.png',dpi=170)
        plt.close(fig)
        after={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in (source,wrist,wrist.parent/'empatica_conversion.json')}
        if original!=after:
            raise ValueError('Source file metadata changed during comparison.')
        all_records.append(dict(subject=subject,visit=visit,dst_date=date,before_days=before_days,sources=original,
            wrist_conversion_report_sha256=wrist_report_sha,clock_resolution=clock,windows=records))
    pd.DataFrame(lag_rows).to_csv(output/'lag_diagnostics.csv',index=False)
    manifest=dict(schema=1,created_at_utc=datetime.now(timezone.utc).isoformat(),parent_pilot=str(args.pilot_run.resolve()),
        parent_plan_sha256=_digest(plan_path),records=all_records,
        method='Native accelerometer norm, per-second min/max display, per-10-second norm SD for diagnostic Spearman correlation.',
        lag_convention='Positive lag moves lower-back timestamps later for diagnostics only. All candidates use identical common UTC bins with >=95% native-rate coverage.',
        limitations='Different sensor placements need not produce matching amplitudes. Correlation is supporting evidence, not proof of absolute synchronization, setup time, or absence of drift.',
        clock_fitted_or_changed=False,signals_interpolated=False,input_metadata_unchanged=True,
        sources={str(p.relative_to(Path(__file__).resolve().parents[1])):_digest(p) for p in (
            Path(__file__).resolve(),Path(sys.modules[read_dp7_as_dataframe_fast.__module__].__file__),
            Path(sys.modules[resolve_recording_clock.__module__].__file__),Path(sys.modules[packet_bounds.__module__].__file__))})
    (output/'comparison.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    print(f'Wrote bounded comparisons: {output}',flush=True)


if __name__=='__main__':
    main()
