import numpy as np
import pytest
import lightgbm as lgb
from inference import *

def test_feature_and_bounds():
    d={k:1.0 for k in DESCRIPTORS}; t=[1.1,2,3]; shots=[(.1,.1),(.5,.2),(1,.3)]
    f=build_frame(d,t,shots)
    assert f[THREE_FEATURES].shape==(3,29)
    np.testing.assert_allclose(f.delta_t,[.1,1,2]); np.testing.assert_allclose(f.rate12_log,np.log1p(.25))
    class Fake:
        def predict(self,x): return np.array([-.5,.4,.1])
    np.testing.assert_allclose(predict(Fake(),'delta_three',f),[.3,.7,.7])
    np.testing.assert_allclose(predict(Fake(),'zero_shot',f),[0,.4,.4])
    with pytest.raises(ValueError): build_frame(d,[1],shots)
    with pytest.raises(ValueError): build_frame(d,t,[(0,.1),(.5,.2),(1,.3)])
    with pytest.raises(ValueError): build_frame(d,t,[(.1,.1),(.5,.2),(1.1,.3)])
    with pytest.raises(ValueError): build_frame(d,t,[(.1,.1),(.5,.2),(1,1.3)])

def test_native_lightgbm_roundtrip(tmp_path):
    # Software unit test only: artificial arrays are not scientific results.
    d={k:1.0 for k in DESCRIPTORS}; f=build_frame(d,np.arange(2.,42.),[(.1,.1),(.5,.2),(1,.3)])
    m=lgb.LGBMRegressor(n_estimators=4,min_child_samples=2,verbosity=-1,n_jobs=1).fit(f[THREE_FEATURES],np.linspace(0,.5,len(f)))
    p=tmp_path/'model.txt'; m.booster_.save_model(str(p)); b=lgb.Booster(model_file=str(p))
    assert b.feature_name()==[k.replace(' ','_') for k in THREE_FEATURES]
    np.testing.assert_allclose(predict(b,'delta_three',f),predict(m,'delta_three',f))
