"""Bannigan V2 inference; numerical scales are the original source scales."""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
import lightgbm as lgb

DESCRIPTORS = ['LA/GA','Polymer_MW','CL Ratio','Drug_Tm','Drug_Pka','Initial D/M ratio','DLC','SA-V','SE','Drug_Mw','Drug_TPSA','Drug_NHA','Drug_LogP']
ZERO_FEATURES = DESCRIPTORS + ['Time','log_time']
THREE_FEATURES = ZERO_FEATURES + ['t1','t2','t3','r1','r2','r3','rate12_log','rate23_log','rate13_log','delta_t','log_delta_t','time_since_first_log','early_release_change','fraction_remaining']
KINDS = ('zero_shot','delta_three')

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def features(kind):
    if kind not in KINDS: raise ValueError('Unknown model')
    return ZERO_FEATURES if kind=='zero_shot' else THREE_FEATURES

def build_frame(values, times, shots=None, allow_missing=False):
    if set(values)!=set(DESCRIPTORS): raise ValueError('Descriptor schema mismatch')
    t=np.asarray(times,dtype=float)
    if t.ndim!=1 or len(t)==0 or not np.isfinite(t).all() or (t<=1).any() or (np.diff(t)<0).any():
        raise ValueError('Prediction times must be finite, ordered and strictly after day 1')
    d=np.array([values[k] for k in DESCRIPTORS],dtype=float)
    if np.isinf(d).any() or (not allow_missing and not np.isfinite(d).all()): raise ValueError('All 13 descriptors must be finite')
    frame=pd.DataFrame({k:np.full(len(t),v) for k,v in zip(DESCRIPTORS,d)})
    frame['Time']=t; frame['log_time']=np.log1p(t)
    if shots is not None:
        s=np.asarray(shots,dtype=float)
        if s.shape!=(3,2) or not np.isfinite(s).all(): raise ValueError('Enter exactly three measured time/release pairs')
        ts,rs=s.T
        if ts[0]<=0 or ts[-1]>1 or (np.diff(ts)<=1e-8).any() or len(set(np.round(ts,8)))!=3: raise ValueError('Three distinct increasing times in (0, 1] days required')
        if (rs<0).any() or (rs>1).any(): raise ValueError('Measured release fractions must be between 0 and 1')
        t1,t2,t3=ts; r1,r2,r3=rs
        for k,v in zip(['t1','t2','t3','r1','r2','r3'],[*ts,*rs]): frame[k]=v
        for name,slope in zip(['rate12_log','rate23_log','rate13_log'],[(r2-r1)/(t2-t1),(r3-r2)/(t3-t2),(r3-r1)/(t3-t1)]): frame[name]=np.sign(slope)*np.log1p(abs(slope))
        frame['delta_t']=t-t3; frame['log_delta_t']=np.log1p(t-t3)
        frame['time_since_first_log']=np.log1p(t-t1)
        frame['early_release_change']=r3-r1; frame['fraction_remaining']=1-r3
    return frame

def predict(model, kind, frame):
    raw=np.asarray(model.predict(frame.loc[:,features(kind)]),dtype=float)
    lower=0.0
    if kind=='delta_three':
        anchor=frame['r3'].to_numpy(dtype=float)
        if not np.all(anchor==anchor[0]): raise ValueError('One profile at a time')
        raw=raw+anchor; lower=float(anchor[0])
    if not np.isfinite(raw).all(): raise ValueError('Nonfinite predictions')
    return np.maximum.accumulate(np.clip(raw,lower,1))

def load_bundle(directory):
    directory=Path(directory)
    meta=json.loads((directory/'metadata.json').read_text())
    if meta['schema_version']!=1 or meta['training']['eligible_profiles']!=71: raise ValueError('Unexpected model provenance')
    models={}
    for kind in KINDS:
        p=directory/(kind+'.txt')
        if digest(p)!=meta['model_sha256'][kind]: raise ValueError('Model checksum mismatch: '+kind)
        models[kind]=lgb.Booster(model_file=str(p))
        if models[kind].feature_name()!=[k.replace(' ','_') for k in features(kind)]: raise ValueError('Feature order mismatch: '+kind)
    return models,meta

def canonical_grid(meta):
    lo,hi=meta['time_support_days']
    # Fixed grid independent of display horizon; cumulative max is grid-dependent.
    t=np.arange(lo,hi,0.1); extra=[v for v in [2,3,7,14,30,60,90,120,180,240] if lo<=v<=hi]
    return np.unique(np.concatenate([t,[lo,hi],extra]))
