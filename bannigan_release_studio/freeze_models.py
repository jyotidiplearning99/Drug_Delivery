"""Run on Roihu with the original experiment and verified source data."""
import argparse, importlib.util, json, shutil, tempfile, sys
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
import sklearn
from inference import DESCRIPTORS, KINDS, features, digest, build_frame, predict, load_bundle

def main():
    p=argparse.ArgumentParser(); p.add_argument('--project',type=Path,required=True); p.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'models'); p.add_argument('--dataset',type=Path); a=p.parse_args()
    root=a.project.resolve(); dest=a.output.resolve()
    if dest.exists(): raise SystemExit('Output exists; refusing overwrite: '+str(dest))
    source=root/'experiments/bannigan_three_shot_final/bannigan_final.py'
    cv=root/'results/bannigan_strict_final'; audit=json.loads((cv/'group5/data_audit.json').read_text())
    dataset=a.dataset or Path(audit['input_file'])
    if digest(dataset)!=audit['input_sha256']: raise ValueError('Source dataset hash differs from evaluated dataset')
    spec=importlib.util.spec_from_file_location('bannigan_final',source); original=importlib.util.module_from_spec(spec); spec.loader.exec_module(original)
    frame,report=original.make_future_rows(original.load_source(dataset)); frame=frame.reset_index(drop=True)
    actual=report['audit']; expected={'source_profiles':181,'eligible_profiles':71,'eligible_drug_polymer_groups':20,'future_rows':1807}
    if any(actual[k]!=v or audit[k]!=v for k,v in expected.items()): raise ValueError('Training cohort does not match evaluated cohort')
    for kind in KINDS:
        if list(original.model_features(kind))!=features(kind): raise ValueError('Feature schema differs from experiment')
    summaries={}
    for run in ['group5','repeat10']:
        s=json.loads((cv/run/'summary.json').read_text()); other=json.loads((cv/run/'data_audit.json').read_text())
        if other['input_sha256']!=audit['input_sha256']: raise ValueError('CV source hash mismatch')
        summaries[run]={k:s['metrics'][k] for k in (*KINDS,'nested_selected')}
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        out=Path(tmp)/'models'; out.mkdir(); models={}; hashes={}
        for kind in KINDS:
            model=original.lgbm_estimator(71); model.fit(frame.loc[:,features(kind)],original.model_target(frame,kind),sample_weight=original.profile_weights(frame))
            path=out/(kind+'.txt'); model.booster_.save_model(str(path)); hashes[kind]=digest(path); models[kind]=model
        # Validate all real development profiles at their original sampled times.
        # This is an implementation check, not an independent accuracy estimate.
        n=0; max_feature=0.; max_pred=0.
        loaded={k:lgb.Booster(model_file=str(out/(k+'.txt'))) for k in KINDS}
        for _,g in frame.groupby('profile_id'):
            g=g.sort_values('Time',kind='stable').reset_index(drop=True)
            shots=[(g[c].iloc[0],g[r].iloc[0]) for c,r in zip(['t1','t2','t3'],['r1','r2','r3'])]
            for kind in KINDS:
                f=features(kind); recreated=build_frame(g.iloc[0][DESCRIPTORS].to_dict(),g.Time.to_numpy(),shots if kind=='delta_three' else None,allow_missing=True)
                # Some source rows may have missing static descriptors; fail rather than silently impute.
                np.testing.assert_allclose(recreated[f].to_numpy(),g[f].to_numpy(),rtol=1e-12,atol=1e-12,equal_nan=True)
                diff=np.abs(recreated[f].to_numpy()-g[f].to_numpy()); max_feature=max(max_feature,float(np.nanmax(diff)))
                expected_pred=original.constrain_profile_curves(g,original.model_predict(kind,models[kind],g),anchor=kind=='delta_three')
                result=predict(loaded[kind],kind,recreated); np.testing.assert_allclose(result,expected_pred,rtol=1e-10,atol=1e-10)
                max_pred=max(max_pred,float(np.max(np.abs(result-expected_pred))))
                assert np.all(np.diff(result)>=0) and np.all((result>=0)&(result<=1))
                if kind=='delta_three': assert np.all(result>=shots[-1][1])
            n+=1
        static=frame.groupby('profile_id')[DESCRIPTORS].first()
        ranges={k:[float(static[k].min()),float(static[k].max())] for k in DESCRIPTORS}
        if not np.isfinite(np.array(list(ranges.values()))).all(): raise ValueError('Missing descriptor range')
        meta={'schema_version':1,'training':actual,'dataset_sha256':audit['input_sha256'],'experiment_sha256':digest(source),'model_sha256':hashes,'seed':71,'model_parameters':models['zero_shot'].get_params(),'development_cv':summaries,'descriptor_ranges':ranges,'descriptor_medians':{k:float(static[k].median()) for k in DESCRIPTORS},'time_support_days':[float(frame.Time.min()),float(frame.Time.max())],'shot_time_ranges':{k:[float(frame[k].min()),float(frame[k].max())] for k in ['t1','t2','t3']},'versions':{'python':sys.version.split()[0],'numpy':np.__version__,'pandas':pd.__version__,'lightgbm':lgb.__version__,'scikit-learn':sklearn.__version__},'implementation_checks':{'profiles_checked':n,'rows_checked':len(frame),'max_feature_difference':max_feature,'max_prediction_difference':max_pred,'independent_validation':False}}
        (out/'metadata.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
        load_bundle(out); shutil.move(str(out),str(dest))
    print(json.dumps(meta['implementation_checks'],indent=2)); print('FROZEN BUNDLE:',dest)
if __name__=='__main__': main()
