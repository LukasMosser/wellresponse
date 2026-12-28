"""Recover plot coordinates from the two specified PDFs. Run with -h for usage."""
from pathlib import Path
import re, csv, argparse, hashlib
import numpy as np
from pypdf import PdfReader

HERE = Path(__file__).resolve().parent
EDGES = np.array([0,5000,20000,40000,50000,65000,80000,85000,90000,100000,
                  120000,135000,150000,162000,180000,200000])
GRID = np.geomspace(2., 200000., 21)
def read(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected PDF version for {path}. Check page, paths and ticks first.")
    return PdfReader(path)

def save(name, header, values, fmt="%.9g"):
    np.savetxt(HERE/name, values, delimiter=",", header=header, comments="", fmt=fmt)

def axis(ticks, values):
    # Least-squares affine calibration of all marked major ticks.
    return np.poly1d(np.polyfit(ticks, values, 1))

def vector(path):
    doc = read(path, "16fa11a6734f7026a1a73d176de9ac5fe6d15b98711df2d3520669199a47d528")
    lines = doc.pages[8].get_contents().get_data().decode("latin1").split("\n")
    def pathxy(a,b,markers=False):
        # One-based inclusive lines in the decompressed, byte-identified page.
        pts = [m.groups() for s in lines[a-1:b] if
               (m:=re.fullmatch(r"([0-9.]+) ([0-9.]+) ([ml])\s*",s))]
        xy = np.array([p[:2] for p in pts],float)
        if markers:
            # Zero-length round-cap strokes. Page paths can restart on a prior point.
            assert all((p[2]=='m' and pts[i+1]==(*p[:2],'l')) or
                       (p[2]=='l' and pts[i-1][:2]==p[:2]) for i,p in enumerate(pts))
            xy = xy[[p[2]=='m' for p in pts]]
        return xy[np.r_[True, np.any(np.diff(xy,axis=0)!=0,axis=1)]].T

    x1=axis([52.632,86.196,119.757,153.32,186.884,220.445,254.008],range(7))
    y1=axis([593.727,632.62,671.512,710.406],range(-2,2))
    for fn,a,b,what in [('step',614,790,'p_unit'),('derivative',791,1011,'d_p_unit_d_ln_t')]:
        x,y=pathxy(a,b)
        assert np.all(np.diff(x)>0)
        save('2001_fig1_'+fn+'.csv','time,'+what,np.c_[10**x1(x),10**y1(y)])
    x,y=pathxy(1104,1145,True)
    assert np.max(abs(x1(x)-np.log10(GRID)))<0.0001
    response={'fig1_model':10**y1(y)}
    y4=axis([142.944,181.837,220.729,259.623],range(-2,2))
    for panel,start,offset in [('fixed',[7197,7220,7243,7266],2.4),
                               ('adjusted',[8330,8353,8376,8399],283.44)]:
        for line in start:
            x,y=pathxy(line,line+20)
            assert np.max(abs(x1(x-offset)-np.log10(GRID)))<0.0001
            color={7197:'black',7220:'green',7243:'yellow',7266:'red',
                   8330:'green',8353:'yellow',8376:'orange',8399:'red'}[line]
            response[panel+'_'+color]=10**y4(y)
    save('2001_nodes.csv','time,'+','.join(response),np.column_stack([GRID,*response.values()]),'%.12g')

    tx=axis([337.867,389.063,440.26,491.458,542.653],np.arange(5)*50000)
    px=axis([341.998,363.092,384.186,405.28,426.374,447.468,468.562],np.arange(7)*10)
    p2=axis([587.518,608.548,629.577,650.609,671.638,692.67,713.699],np.arange(7)*10)
    x,y=pathxy(3977,4485)
    assert np.all(np.diff(x)>0)
    save('2001_fig3_black.csv','time_plot,p_clean_line',np.c_[tx(x),px(y)],['%.4f','%.6f'])
    for a,b,mode in [(1899,2395,"adjusted"),(2952,3448,"fixed")]:
        x,y=pathxy(a,b)
        assert np.all(np.diff(x)>0)
        save("2001_fig2_"+mode+".csv","time_plot,p_fitted_line",np.c_[tx(x),p2(y)],['%.4f','%.6f'])
    pt=[pathxy(i,j,True) for i,j in [(4488,5039),(5041,5592),(5594,6145),(1344,1896),(2398,2950)]]
    x=pt[0][0]
    assert len(x)==273 and np.all(np.diff(x)>0) and all(np.array_equal(x,v[0]) for v in pt)
    assert np.array_equal(pt[3],pt[4])
    pg,py,pr=[px(v[1]) for v in pt[:3]]
    e2=pr-p2(pt[3][1])
    print("Figs 2/3 max |red pressure - second rendering|",max(abs(e2)))
    assert max(abs(e2))<.003
    raw=tx(x)
    # Only snap an observation to a boundary if its plotted coordinate agrees within 2 time units.
    # Preserve unsnapped values as well for sensitivity checks.
    nearest=EDGES[np.argmin(abs(raw[:,None]-EDGES),axis=1)]
    boundary=abs(raw-nearest)<2
    time=np.where(boundary,nearest,raw)
    assert np.all(np.diff(time)>0) and time[-1]==EDGES[-1]
    save('2001_pressure.csv','time,time_plot,snapped_to_edge,p_green,p_yellow,p_red,p_red_fig2,x_pdf_pt',
        np.c_[time,raw,boundary,pg,py,pr,p2(pt[3][1]),x],
        ['%.4f','%.4f','%d','%.6f','%.6f','%.6f','%.6f','%.3f'])
    print("Marker count, snapped times, max pressure scaling discrepancy",
          len(time),time[boundary],max(abs((pr-pg)-10*(py-pg))))
    qt=axis([54.391,105.587,156.784,207.979,259.177],np.arange(5)*50000)
    qy=axis([341.998,367.092,392.185,417.279,442.372,467.468],range(6))
    rates=[]
    for a,b in [(3626,3681),(3684,3739),(3742,3799)]:
        x,y=pathxy(a,b)
        j=np.flatnonzero(np.diff(y)!=0)
        assert len(j)==15
        end=qt((x[j]+x[j+1])/2)
        assert np.max(abs(end-EDGES[1:]))<40
        rates.append(np.where(y[j]==341.998,0.,qy(y[j])))
    qb,qy_,qr=rates
    nominal=np.round(qb*2)/2
    assert max(abs(qb-nominal))<.0002
    print('Max switch discrepancy, nominal q rounding, q scaling discrepancy',
          max(abs(end-EDGES[1:])),max(abs(qb-nominal)),max(abs(qr-qb-10*(qy_-qb))))
    save('2001_rates.csv','start,end,q_nominal_green,q_black_plot,q_yellow,q_red,switch_midpoint_plot',
         np.c_[EDGES[:-1],EDGES[1:],nominal,qb,qy_,qr,end],['%d','%d','%.1f','%.6f','%.6f','%.6f','%.3f'])

def journal(path):
    doc=read(path,"f9e35dce45fdc4ed05c3fdb01de3cd5f852c3102472ee6036bb830495f470ee4")
    # Hand transcription, table 1. Third start prints "20,0000", normalized by adjacency.
    table=[
        ('1.288282','1.573339','1.573346'),('5.445387','5.221854','5.221788'),
        ('3.291537','3.140701','3.140724'),('0.8479673','1.032648','1.032706'),
        ('1.900555','2.079354','2.079401'),('3.832633','4.241078','4.241070'),
        ('3.036128','2.699619','2.699641'),('3.784366','3.732437','3.732430')]
    with (HERE/'2008_table1.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['start','end','q_measured','q_onur','q_von_schroeter'])
        for j,(a,b) in enumerate(zip(EDGES,EDGES[1:])):
            w.writerow([a,b,*(table[j//2] if j%2==0 else ('0.000000',)*3)])
    print('Table 1 max difference',max(abs(float(b)-float(c)) for a,b,c in table))
    im=next(i.image for i in doc.pages[5].images if i.image.size==(995,812))
    assert im.mode=='CMYK'
    K=np.asarray(im)[:,:,3].astype(float)
    # Image coordinates are zero-based pixel centres, y increases downwards.
    logt=axis([111.5,250.3,389.1,528.1,666.9,805.7,944.5],range(7))
    logd=axis([729,559.5,390.4,220.6,51.2],range(-2,3))
    seed=[(153,639),(188,605),(222,580),(257,557),(292,529),(327,487),(361,437),
          (396,397),(431,359),(466,333),(500,316),(535,307),(570,326),(605,373),
          (640,416),(674,426),(709,429),(744,429),(778,426),(813,434),(848,457)]
    dots=[]
    for x,y in seed:
        yy,xx=np.mgrid[y-13:y+14,x-13:x+14]
        k=K[yy,xx]
        # Fit a disc to the grey ink. Mask the black lines that overprint the dots.
        good=(k<=155)
        def loss(c):
            u,v,r=c
            dist=np.hypot(xx-u,yy-v)
            return np.mean((np.clip(r+.5-dist,0,1)[good]-k[good]/143.)**2)
        fit=min(((x+i/4,y+j/4,r) for i in range(-6,7) for j in range(-6,7)
                for r in (9.,9.25,9.5,9.75)),key=loss)
        dots.append(fit)
    x,y,r=np.array(dots).T
    print("Max node alignment discrepancy in pixels",max(abs((logt(x)-np.log10(GRID))/logt[1])))
    assert max(abs(logt(x)-np.log10(GRID)))<.012
    d=10**logd(y)
    h=np.diff(np.log(GRID))
    dz=np.diff(np.log(d))
    # Eq. 13 in stable integrated log-linear form, using *digitized* grey dots.
    u=d[0]+np.r_[0.,np.cumsum(h*d[:-1]*np.divide(np.expm1(dz),dz,out=np.ones_like(dz),where=dz!=0))]
    # Read black ink near the upper solid line. Low-time curves overlap.
    solid=[]
    for xi,ui in zip(x,u):
        y0=(np.log10(ui)-logd[0])/logd[1]
        ii=np.flatnonzero(K[:,int(round(xi))]>200)
        ii=ii[abs(ii-y0)<12]
        solid.append((np.median(ii)-y0) if len(ii) else np.nan)
    print("Eq. 13 vs solid ink median offsets (pixels)",np.round(solid,2))
    save('2008_fig1.csv','time_grid,time_plot,d_von_schroeter_plot,p_unit_integrated,x_pixel,y_pixel,radius_pixel,solid_minus_integrated_y_pixel',
         np.c_[GRID,10**logt(x),d,u,x,y,r,solid],['%.12g','%.7g','%.7g','%.7g','%.2f','%.2f','%.2f','%.3f'])

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('spe71574',type=Path)
    ap.add_argument('spe102575_journal',type=Path)
    args=ap.parse_args()
    vector(args.spe71574)
    journal(args.spe102575_journal)
