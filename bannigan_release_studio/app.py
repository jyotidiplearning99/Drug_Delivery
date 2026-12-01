import json
import hmac
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from inference import DESCRIPTORS, load_bundle, canonical_grid, build_frame, predict

st.set_page_config(page_title='PLGA Release Studio | RAPID V2',page_icon='🧪',layout='wide')

def require_access():
    try:
        password = st.secrets["app_password"]
    except Exception:
        password = None

    if not isinstance(password, str) or not password.strip():
        st.error("Access password is not configured.")
        st.stop()

    if st.session_state.get("rapid_authenticated", False):
        if st.sidebar.button("Log out"):
            st.session_state.clear()
            st.rerun()
        return

    st.title("🧪 PLGA Release Studio — RAPID V2")
    st.caption("Restricted research access")

    with st.form("rapid_login", clear_on_submit=True):
        entered = st.text_input(
            "Access password", type="password"
        )
        submitted = st.form_submit_button(
            "Unlock application", type="primary"
        )

    if submitted:
        if hmac.compare_digest(
            entered.encode("utf-8"),
            password.encode("utf-8")
        ):
            st.session_state["rapid_authenticated"] = True
            st.rerun()
        else:
            st.error("Incorrect password.")

    st.stop()

require_access()

@st.cache_resource
def load(): return load_bundle(Path(__file__).resolve().parent/'models')
st.title('🧪 PLGA Release Studio — RAPID V2')
st.caption('Frozen LightGBM research preview · strictly observed three-shot · prediction after day 1')
st.warning('Research prototype. Not externally validated. Not for treatment, manufacturing release, or regulatory decisions.')
try: models,meta=load()
except Exception as ex:
    st.error('Frozen model bundle unavailable or invalid. Run freeze_models.py on Roihu first.'); st.code(str(ex)); st.stop()
with st.sidebar:
    st.header('Model provenance')
    st.write('Bannigan-only · 71 eligible formulations · 20 drug–polymer groups · 1,807 future rows')
    st.write('Zero-shot: 15 features; delta three-shot: 29 features. Both fitted on the same eligible subset.')
    for run,label in [('group5','5-fold group-held-out'),('repeat10','Repeated 10-split')]:
        cv=meta['development_cv'][run]; st.metric(label+' MAE — delta three',f"{cv['delta_three']['mean_outer_mae']:.5f}"); st.caption(f"Zero-shot: {cv['zero_shot']['mean_outer_mae']:.5f}; nested selected: {cv['nested_selected']['mean_outer_mae']:.5f}")
    st.caption('Historical development CV, not independent test results for the frozen models. Repeated test groups overlap.')
    st.caption('Physical bounds and cumulative maximum on a fixed prediction grid; not an isotonic fit.')
    st.write('Source SHA-256'); st.code(meta['dataset_sha256'])
    st.write('Implementation checks'); st.json(meta['implementation_checks'])
mode=st.radio('Prediction mode',['Zero-shot only','Three-shot + matched zero-shot'],index=0,horizontal=True)
three=mode.startswith('Three')
labels={'LA/GA':'LA/GA (source encoding)','Polymer_MW':'Polymer molecular weight','CL Ratio':'CL ratio (source encoding)','Drug_Tm':'Drug melting point','Drug_Pka':'Drug pKa','Initial D/M ratio':'Initial drug-to-matrix ratio (source encoding)','DLC':'Drug loading capacity (source encoding)','SA-V':'SA-V (source encoding)','SE':'SE (source encoding)','Drug_Mw':'Drug molecular weight','Drug_TPSA':'Drug TPSA','Drug_NHA':'Drug NHA (source encoding)','Drug_LogP':'Drug LogP'}
with st.form('predict'):
    st.subheader('Describe your formulation')
    st.caption('All 13 inputs use original Bannigan numerical scales. Defaults are marginal training medians, not a real formulation or a validation example. Verify units against source documentation before entering values.')
    values={}
    for heading,keys in [('Drug descriptors',['Drug_Mw','Drug_Tm','Drug_Pka','Drug_TPSA','Drug_NHA','Drug_LogP']),('Polymer descriptors',['LA/GA','Polymer_MW','CL Ratio']),('Formulation descriptors',['Initial D/M ratio','DLC','SA-V','SE'])]:
        st.markdown('**'+heading+'**'); cols=st.columns(3)
        for i,k in enumerate(keys):
            lo,hi=meta['descriptor_ranges'][k]
            with cols[i%3]: values[k]=st.number_input(labels[k],value=float(meta['descriptor_medians'][k]),format='%.6f',help=f'Training range: {lo:g} to {hi:g}; original scale.',key=k)
    shots=None
    if three:
        st.subheader('Three genuinely measured early observations')
        st.caption('Enter the earliest three distinct positive-time measurements within day 1, in chronological order. Release is entered as a percentage, converted to a fraction for the model. No interpolated or guessed values.')
        shots=[]
        for i in range(3):
            c1,c2=st.columns(2); t=c1.text_input(f'Measurement {i+1}: time (days)',key=f't{i}'); r=c2.text_input(f'Measurement {i+1}: release (%)',key=f'r{i}'); shots.append((t,r))
    submitted=st.form_submit_button('Predict release curve',type='primary')
if submitted:
    st.session_state.pop('bannigan_result',None)
    try:
        t=canonical_grid(meta); obs=None if shots is None else [(float(x),float(y)/100) for x,y in shots]
        f=build_frame(values,t,obs); curve=pd.DataFrame({'Time_days':t,'Zero_shot_release_percent':100*predict(models['zero_shot'],'zero_shot',f)})
        if obs is not None: curve['Three_shot_release_percent']=100*predict(models['delta_three'],'delta_three',f)
        outside=[k for k,v in values.items() if not meta['descriptor_ranges'][k][0]<=v<=meta['descriptor_ranges'][k][1]]
        shot_out=[] if obs is None else [f't{i+1}' for i,(x,_) in enumerate(obs) if not meta['shot_time_ranges'][f't{i+1}'][0]<=x<=meta['shot_time_ranges'][f't{i+1}'][1]]
        st.session_state['bannigan_result']=(curve,obs,values,outside,shot_out)
    except (ValueError,TypeError,RuntimeError) as ex: st.error(str(ex))
record=st.session_state.get('bannigan_result')
if record:
    curve,obs,values,outside,shot_out=record
    st.subheader('Predicted cumulative release')
    if outside or shot_out: st.warning('Outside marginal training ranges: '+', '.join(outside+shot_out)+'. Extrapolation is unreliable.')
    if obs and any(obs[i][1]<obs[i-1][1] for i in [1,2]): st.warning('Early measurements decline. The model preserves observed values and anchors predictions to the third measurement; review measurement noise.')
    lo,hi=meta['time_support_days']; horizon=st.slider('Display through day',min_value=float(lo),max_value=float(hi),value=float(min(hi,max(lo,60))),key='horizon')
    fig=go.Figure()
    for name in curve.columns[1:]: fig.add_trace(go.Scatter(x=curve.Time_days,y=curve[name],mode='lines',name=name.replace('_',' '),line={'dash':'dash'} if name.startswith('Zero') and obs else None))
    if obs: fig.add_trace(go.Scatter(x=[x for x,y in obs],y=[100*y for x,y in obs],mode='markers',name='Measured early observations',marker={'size':10}))
    fig.update_layout(xaxis={'title':'Time (days)','range':[0 if obs else lo,horizon]},yaxis={'title':'Cumulative release (%)','range':[0,100]},height=460,legend={'orientation':'h'})
    st.plotly_chart(fig,use_container_width=True)
    st.caption(f'Model grid: {lo:.4g}–{hi:.4g} days. No prediction at or before day 1. Changing the display horizon does not change the predictions. Dense-grid projection may differ from original CV sampled-time projection.')
    col=curve.columns[-1]; cols=st.columns(3)
    for c,day in zip(cols,[7,14,30]):
        hit=curve.loc[np.isclose(curve.Time_days,day,rtol=0,atol=1e-9),col]; c.metric(f'Day {day}','Outside support' if hit.empty else f'{hit.iloc[0]:.1f}%')
    st.download_button('Download predicted curve CSV',curve.to_csv(index=False),file_name='rapid_v2_curve.csv',mime='text/csv')
    st.download_button('Download input and provenance JSON',json.dumps({'descriptors_source_scale':values,'shots_days_fraction':obs,'model_sha256':meta['model_sha256'],'dataset_sha256':meta['dataset_sha256'],'time_grid_days':curve.Time_days.tolist(),'warning':'Research only; not independently validated'},indent=2),file_name='rapid_v2_inputs.json',mime='application/json')
else: st.info('Enter formulation inputs and select Predict release curve.')
with st.expander('Important interpretation and limitations'):
    st.write('Only 71 of 181 source formulations qualified for the early-observation protocol. Zero-shot uses this same subset and may require laboratory-derived descriptors. A numerical result is not proof of chemical feasibility. Within-range values do not establish joint distribution support. Three-shot uses measured observations, not the source fixed-time derived T columns. No calibrated uncertainty interval or independent external validation is available. Monotonicity is a mathematical constraint, not evidence of correct kinetics. The 0.11 MAE target was not met. No direct MAE comparison to the original author fixed-time results or Bao model is justified.')
