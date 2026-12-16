"""Pinned official MobGap extraction, imported only in the gait worker.

Production uses Ionescu and trust_gravity, without the study episode correction
or its historical stride-edge guard. Scientific extraction matches the pilot.
"""
from __future__ import annotations

from types import SimpleNamespace
import numpy as np
import pandas as pd

SENSOR = ['acc_x', 'acc_y', 'acc_z', 'gyr_x', 'gyr_y', 'gyr_z']
BODY = ['acc_is', 'acc_ml', 'acc_pa', 'gyr_is', 'gyr_ml', 'gyr_pa']


def make_pipeline(cohort, *, reorient=True, correction_mode='trust_gravity'):
    from mobgap.pipeline import MobilisedPipelineHealthy, MobilisedPipelineImpaired
    from mobgap.gait_sequences import GsdIonescu
    from mobgap.re_orientation import ReorientationMethodDM

    if cohort not in ('HA', 'COPD', 'CHF', 'PD', 'MS', 'PFF'):
        raise ValueError(f'Unsupported cohort: {cohort}')
    if correction_mode != 'trust_gravity' or not reorient:
        raise ValueError('Production requires trust_gravity with reorientation enabled.')
    cls = MobilisedPipelineHealthy if cohort in ('HA', 'COPD', 'CHF') else MobilisedPipelineImpaired
    return cls(gait_sequence_detection=GsdIonescu(),
               per_gs_reorientation=ReorientationMethodDM(correction_mode=correction_mode) if reorient else None,
               dmo_aggregation=None, retain_intermediate_results=True)


def run_segment(data, metadata, *, reorient=True, correction_mode='trust_gravity'):
    """Use upstream algorithms; retain diagnostic uncertainty and stride provenance."""
    from dare_wearables.lower_back.gait.events import add_bout_event_counts

    if len(data) < 100:
        raise ValueError('Pilot segment must contain at least one second.')
    index = data.index
    if (not isinstance(index, pd.DatetimeIndex) or index.tz is None or index.has_duplicates
            or not index.is_monotonic_increasing
            or not np.allclose(np.diff(index.as_unit('ns').asi8)/1e9, .01, rtol=.02, atol=.00005)):
        raise ValueError('Pilot requires continuous, aware native 100-Hz input.')
    sensor = data[SENSOR].reset_index(drop=True)
    if not np.isfinite(sensor.to_numpy()).all():
        raise ValueError('Nonfinite input signal.')
    datapoint = SimpleNamespace(data_ss=sensor, sampling_rate_hz=100.,
        participant_metadata=dict(cohort=metadata['cohort'], height_m=metadata['participant_height_m'],
                                  sensor_height_m=metadata['sensor_height_m']),
        recording_metadata=dict(measurement_condition='free_living'), group_label='isolated_pilot')
    pipeline = make_pipeline(metadata['cohort'], reorient=reorient, correction_mode=correction_mode).run(datapoint)
    gs = pipeline.gait_sequence_detection_.gs_list_.copy()
    rows, examples = [], []
    if reorient:
        for item in pipeline.gs_iterator_.raw_results_:
            result = getattr(item.result, 'reorientation_result', None)
            if not hasattr(result, 'orientation_resolved'):
                continue
            region = item.input.region
            original = item.input.data[SENSOR].to_numpy()
            corrected = result.data_corrected[BODY].to_numpy()
            for start in (0, 3):
                np.testing.assert_allclose(np.linalg.norm(original[:, start:start+3], axis=1),
                    np.linalg.norm(corrected[:, start:start+3], axis=1), rtol=0, atol=1e-10)
            gravity, pa = [r.as_matrix() for r in result.correction_rotations]
            pa_flip = not np.allclose(pa, np.eye(3), rtol=0, atol=1e-12)
            total = pa @ gravity
            row = dict(gs_id=region.id, start=int(region.start), end=int(region.end),
                family=result.family, phase=result.phase, correction_applied=result.correction_applied,
                orientation_resolved=result.orientation_resolved, unresolved_reason=result.unresolved_reason,
                pa_flip=pa_flip, gravity_correction=not np.allclose(gravity, np.eye(3), rtol=0, atol=1e-12),
                correction_action=result.correction_action,
                mean_is_mps2=float(original[:, 0].mean()), mean_ml_mps2=float(original[:, 1].mean()),
                **{f'r{i}{j}':total[i,j] for i in range(3) for j in range(3)})
            rows.append(row)
            if 10 <= (region.end-region.start)/100 <= 180:
                examples.append((row, result.data_corrected, item.input.data))
        qc = pd.DataFrame(rows, columns=['gs_id','start','end','family','phase','correction_applied',
            'orientation_resolved','unresolved_reason','pa_flip','gravity_correction','correction_action',
            'mean_is_mps2','mean_ml_mps2',*[f'r{i}{j}' for i in range(3) for j in range(3)]])
        qc = qc.astype({'gs_id':gs.index.dtype, 'start':gs.start.dtype, 'end':gs.end.dtype})
        if not pd.Index(qc.gs_id).equals(gs.index):
            raise ValueError('Upstream orientation diagnostics do not match every detected sequence.')
    else:
        qc = gs.reset_index().assign(family='not_estimated', correction_applied=False,
            orientation_resolved=False, unresolved_reason='disabled', pa_flip=False, gravity_correction=False)
    wb = pipeline.per_wb_parameters_.copy()
    native = wb.copy()
    turns = pipeline.raw_turn_list_
    if turns.empty:
        turns = pd.DataFrame(columns=['start','end'])
    counts = add_bout_event_counts(wb, pipeline.raw_ic_list_, turns)
    # Keep upstream counts and the existing study counting convention separately.
    native['study_step_count'] = counts.n_raw_initial_contacts
    native['study_n_turns'] = counts.n_turns
    strides = pipeline.per_stride_parameters_
    bout_qc = []
    if not wb.empty:
        stride_rows = strides.reset_index()
        evidence = qc.set_index('gs_id')
        if not evidence.index.is_unique:
            raise ValueError('Candidate orientation identifiers must be unique.')
        for wb_id, row in wb.iterrows():
            ids = stride_rows.loc[stride_rows.wb_id.eq(wb_id), 'original_gs_id'].unique()
            if not len(ids) or not pd.Index(ids).isin(evidence.index).all():
                raise ValueError('Assembled bout lacks complete candidate provenance.')
            support = evidence.loc[ids]
            bout_qc.append(dict(wb_id=wb_id, start=int(row.start), end=int(row.end),
                orientation_resolved=bool(support.orientation_resolved.all()),
                unknown_sequences=int((~support.orientation_resolved).sum()),
                corrected_sequences=int(support.correction_applied.sum()), pa_flipped_sequences=int(support.pa_flip.sum())))
    return dict(pipeline=pipeline, sequences=qc, bouts=native,
                bout_qc=pd.DataFrame(bout_qc, columns=['wb_id','start','end','orientation_resolved',
                    'unknown_sequences','corrected_sequences','pa_flipped_sequences']),
                strides=strides, examples=examples)
