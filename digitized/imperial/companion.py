"""Extract the comparison case from SPE 77688-MS, Figs. 3 & 4 on PDF page 7."""
from pathlib import Path
import argparse
import re
import numpy as np
from extract import read, axis, save, GRID, HERE, EDGES

def timestamps(raw):
    """Infer a repeated sampling schedule without consulting pressures or fit results."""
    # At an apparent switch, attribute a sample to the period just ending.
    edge=EDGES[np.argmin(abs(raw[:,None]-EDGES),axis=1)]
    at_edge=np.where(abs(raw-edge)<2,edge,raw)
    start=EDGES[np.searchsorted(EDGES,at_edge,side='left')-1]
    offsets=raw-start
    order=np.argsort(offsets)
    groups=np.split(order,np.flatnonzero(np.diff(offsets[order])>4.)+1)
    lag=np.zeros_like(raw)
    rows=[]
    for g in groups:
        a=offsets[g]
        lag[g]=round(np.median(a))
        rows.append((lag[g[0]],len(g),min(a),np.median(a),max(a)))
    time=start+lag
    assert len(groups)==20 and max(abs(time-raw))<2 and np.all(np.diff(time)>0)
    save('2002_lag_clusters.csv','inferred_lag,count,min_lag,median_lag,max_lag',
         rows,['%d','%d','%.5f','%.5f','%.5f'])
    return time,at_edge,start,lag

def extract(path):
    doc=read(path,'809bcc198cc0035ee069c2f1758c96b6859d821ad457d744299d4ff34266e59b')
    lines=doc.pages[6].get_contents().get_data().decode('latin1').split('\n')
    def coords(a,b,dots=False):
        pts=[m.groups() for s in lines[a-1:b] if
             (m:=re.fullmatch(r"([0-9.]+) ([0-9.]+) ([ml])\s*",s))]
        if dots:
            assert all((p[2]=='m' and pts[i+1]==(*p[:2],'l')) or
                       (p[2]=='l' and pts[i-1][:2]==p[:2]) for i,p in enumerate(pts))
            pts=pts[::2]
        xy=np.array([p[:2] for p in pts],float)
        return xy[np.r_[True,np.any(np.diff(xy,axis=0)!=0,axis=1)]].T
    xt=axis([3355.82,3877.11,4398.43,4919.74,5441.03],np.arange(5)*50000)
    yp=axis([3502.59,3708.89,3915.18,4121.47,4327.76,4534.06,4740.37],np.arange(7)*10)
    xq=axis([525.502,1045.3,1565.12,2084.92,2604.73],np.arange(5)*50000)
    yq=axis([3503.04,3739.02,3975,4210.98,4446.96,4682.97],range(6))
    xd=axis([3325.03,3674.55,4024.04,4373.56,4723.08,5072.57,5422.09],range(7))
    yd=axis([5832.48,6237.51,6642.52,7047.54],range(-2,2))
    xg,yg=coords(4283,5101,True)
    xr,yr=coords(5103,5921,True)
    assert len(xr)==273 and np.all(np.diff(xr)>0) and np.array_equal(xr,xg)
    raw=xt(xr)
    t,te,start,lag=timestamps(raw)
    save('2002_pressure.csv','time_inferred,time_plot,time_boundary_only,start_for_lag,lag_inferred,p_red_5pct,p_green_0p5pct,x_stream,y_red_stream,y_green_stream',
        np.c_[t,raw,te,start,lag,yp(yr),yp(yg),xr,yr,yg],
        ['%d','%.5f','%.5f','%d','%d','%.7f','%.7f','%.2f','%.2f','%.2f'])
    print('Raw to reconstructed times, largest absolute change',max(abs(t-raw)))
    rates=[]
    for a,b in [(3319,3379),(3381,3442),(3444,3505)]:
        x,y=coords(a,b)
        j=np.flatnonzero(np.diff(y)!=0)
        assert len(j)==15
        ends=xq((x[j]+x[j+1])/2)
        assert max(abs(ends-EDGES[1:]))<40
        rates.append(np.where(y[j]==3503.04,0.,yq(y[j])))
    qb,qy,qr=rates
    tab=np.genfromtxt(HERE/'2008_table1.csv',names=True,delimiter=',')
    err=qr-tab['q_measured']
    print('Table 1 vs Fig. 4, max absolute rate difference',max(abs(err)))
    assert max(abs(err))<0.0001
    save('2002_rates.csv','start,end,q_black_plot,q_yellow_plot,q_red_plot,q_red_minus_table1,switch_midpoint_plot',
        np.c_[EDGES[:-1],EDGES[1:],qb,qy,qr,err,ends],
        ['%d','%d','%.7f','%.7f','%.7f','%.8f','%.4f'])
    # First solid purple polyline. A separate dashed line follows it.
    x,y=coords(2890,2910)
    assert max(abs(xd(x)-np.log10(GRID)))<1e-4
    d=10**yd(y)
    points=np.genfromtxt(HERE/'2008_fig1.csv',names=True,delimiter=',')
    rel=d/points['d_von_schroeter_plot']-1
    print('Fig. 3 vs journal Fig. 1, max relative derivative difference',max(abs(rel)))
    assert max(abs(rel))<.006
    save('2002_nodes.csv','time,d_purple_solid,d_relative_to_2008_minus_one',
         np.c_[GRID,d,rel],['%.12g','%.9g','%.8f'])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('spe77688_conference',type=Path)
    extract(p.parse_args().spe77688_conference)
