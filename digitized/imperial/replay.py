"""Numerical replay of SPE 102575-PA Table 1 and SPE 71574 Figs. 2 & 4.

No PDFs or network needed. Uses the local forward operator and a fresh
variable-projection fit. Table estimates and plotted outputs are scoring data only.
"""
from pathlib import Path
import csv
import sys
import argparse
import numpy as np
from scipy.optimize import least_squares

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from verify_deconvolution import design, curvature

GRID=np.geomspace(2.,200000.,21)
def load(name):
    return np.genfromtxt(HERE/(name+'.csv'),delimiter=',',names=True)

def rms(a):
    return np.sqrt(np.mean(np.square(a)))

def export(name,header,a):
    np.savetxt(HERE/(name+'.csv'),a,delimiter=',',header=header,comments='',fmt='%.11g')

def fit(t,p,s,qm,*,mode,lam,nu,free_rates=True,initial=0.5):
    """Profile over nonzero rates and optionally initial pressure. Known zeros stay closed."""
    live=(qm!=0) & free_rates
    fixed=~live
    if mode=='2008':
        D,k=curvature(GRID)
        base=60.
    elif mode=='2001':
        D=np.diff(np.eye(len(GRID)),axis=0)/np.diff(np.log(GRID))[:,None]
        D=D/np.linalg.norm(D,'fro')
        k=np.zeros(len(D))
        base=0.
    else:
        raise ValueError(mode)
    def profile(z,detail=False):
        G=design(t,s,GRID,z)
        # Drop = G q. Add a column for -p0 when fitting the absolute pressure level.
        A=G[:,live]
        R=np.sqrt(nu)*np.eye(live.sum())
        if mode=='2001':
            A=np.column_stack((-np.ones(len(p)),A))
            R=np.column_stack((np.zeros(live.sum()),R))
        M=np.vstack((A,R))
        b=np.r_[base-p-G[:,fixed]@qm[fixed],np.sqrt(nu)*qm[live]]
        v,_,rank,_=np.linalg.lstsq(M,b,rcond=None)
        if rank!=M.shape[1]:
            raise ValueError("Rank-deficient inner problem")
        if detail:
            q=qm.copy()
            q[live]=v[1:] if mode=='2001' else v
            p0=v[0] if mode=='2001' else base
            return p0,q,p0-G@q
        return np.r_[M@v-b,np.sqrt(lam)*(D@z-k)]
    sol=least_squares(profile,np.full(len(GRID),np.log(initial)),method='trf',
                      jac='3-point',ftol=1e-13,gtol=1e-10,xtol=1e-12,max_nfev=500)
    if not sol.success or not np.isfinite(sol.cost):
        raise RuntimeError(sol.message)
    return sol.x,*profile(sol.x,True),2*sol.cost

def later():
    inputs=load('2002_pressure')
    tab=load('2008_table1')
    s,qm,p=tab['start'],tab['q_measured'],inputs['p_red_5pct']
    flow=qm>0
    # Keep choices fixed across the three timing hypotheses. No tuning to reference rates.
    results={}
    for label,key in [('plot','time_plot'),('edge','time_boundary_only'),('repeat','time_inferred')]:
        t=inputs[key]
        assert len(t)==273 and np.all(np.diff(t)>0) and t[-1]<=GRID[-1]
        results[label]=fit(t,p,s,qm,mode='2008',lam=1.21351,nu=44.8676)
    t=inputs['time_inferred']
    results['recomputed_lambda']=fit(t,p,s,qm,mode='2008',lam=424.868/np.linalg.norm(curvature(GRID)[0],'fro')**2,nu=44.8676)
    for initial in (.1,1.5):
        z,_,q,_,cost=fit(t,p,s,qm,mode='2008',lam=1.21351,nu=44.8676,initial=initial)
        assert np.max(abs(z-results['repeat'][0]))<1e-5
        assert np.max(abs(q-results['repeat'][2]))<1e-5
    dref=load('2002_nodes')['d_purple_solid']
    draster=load('2008_fig1')['d_von_schroeter_plot']
    qon=tab['q_onur']
    qvs=tab['q_von_schroeter']
    with (HERE/'replay_summary.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['timing_or_variant','objective','pressure_rms','max_abs_q_vs_onur',
                    'max_abs_q_vs_von_schroeter','rms_rel_d_vs_2002','max_abs_rel_d_vs_2002',
                    'max_abs_rel_d_vs_2008'])
        for label,(z,p0,q,ph,cost) in results.items():
            ed=np.exp(z)/dref-1
            metrics=(cost,rms(p-ph),max(abs(q-qon)),max(abs(q-qvs)),rms(ed),
                     max(abs(ed)),max(abs(np.exp(z)/draster-1)))
            w.writerow([label]+[f'{v:.10g}' for v in metrics])
            print(label,', '.join(f'{v:.7g}' for v in metrics))
            assert np.all(q[~flow]==0)
    z,_,q,ph,_=results['repeat']
    export('replay_rates','start,end,q_measured,q_replay,q_onur,q_von_schroeter,replay_minus_onur,replay_minus_von_schroeter',
           np.c_[s,tab['end'],qm,q,qon,qvs,q-qon,q-qvs])
    export('replay_nodes','time,d_replay,d_2002_vector,d_2008_raster,rel_diff_vs_2002,rel_diff_vs_2008,d_plot_time_replay',
           np.c_[GRID,np.exp(z),dref,draster,np.exp(z)/dref-1,np.exp(z)/draster-1,np.exp(results['plot'][0])])
    export('replay_pressure','time_inferred,p_input,p_replay,p_input_minus_replay',np.c_[t,p,ph,p-ph])
    # Loose checks for accidental file, unit or solver regressions, not field-validation criteria.
    assert np.max(abs(q-qon))<.0001 and np.max(abs(np.exp(z)/dref-1))<.015

def earlier():
    rates=load('2001_rates')
    s,qb,qr=rates['start'],rates['q_nominal_green'],rates['q_red']
    p=load('2001_pressure')
    nodes=load('2001_nodes')
    fixed=load('2001_fig2_fixed')
    # Test two readings of the earlier figure using its own fixed-rate output.
    pred=design(fixed['time_plot'],s,GRID,np.log(nodes['fixed_red']))
    for q in (qb,qr):
        y=fixed['p_fitted_line']+pred@q
        print('2001 fixed curve shape RMS after fitting only intercept',np.std(y))
    step=load('2001_fig1_step')
    line=load('2001_fig3_black')
    pred=60-np.interp(line['time_plot'][:,None]-s,np.r_[0,step['time']],
                      np.r_[0,step['p_unit']])@np.diff(qb,prepend=0)
    print('2001 black forward RMS',rms(line['p_clean_line']-pred))
    assert rms(line['p_clean_line']-pred)<.02
    with (HERE/'replay_2001.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['pressure_series','rate_mode','p_initial','pressure_rms','rms_log_d_vs_fig4','rms_pressure_vs_fig2'])
        for color in ('green','yellow','red'):
            pm=p['p_'+color]
            for tag in ('fixed','adjusted'):
                z,p0,q,ph,_=fit(p['time'],pm,s,qb,mode='2001',lam=424.8,nu=44.87,free_rates=tag=='adjusted')
                dz=z-np.log(nodes[tag+'_'+color])
                check=''
                if color=='red':
                    curve=load('2001_fig2_'+tag)
                    check=rms(p0-design(curve['time_plot'],s,GRID,z)@q-curve['p_fitted_line'])
                w.writerow([color,tag,p0,rms(pm-ph),rms(dz),check])

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--plot',action='store_true',help='Regenerate the comparison chart using Matplotlib')
    args=ap.parse_args()
    later()
    earlier()
    if args.plot:
        from chart import plot
        plot()
