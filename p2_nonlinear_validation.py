                                                                               
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import argparse, json, platform
from pathlib import Path
import numpy as np
import scipy
from scipy.fft import fft2,ifft2,fft,ifft,fftfreq
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

                                                                               
                                                                       
TABLE=[(0.,.1,.707661654),(.1,.1,.713775492),(.5,.1,.738211572),(.5,.5,.735518650),(1.,.1,.768198543),(1.,1.,.76016)]

def run(phys,gp,probes,n=96,steps=500,domain=1.,charge=1,moments=True):
    D=1.; E=-.09 if phys else -1.; d=2.023 if phys else .5
    e=-.0334 if phys else -.5; sx=1. if phys else 2**-.5; st=sx
    L=1.4; u=14.3 if phys else 16.
    z0=np.sqrt((1+sx*sx)/(2*(1+d*d/sx**2)))
                                                                                
    dx=20*domain/n; dt=32*domain/(2*n)
    x=np.arange(-n//2,n//2)*dx; t=np.arange(-n,n)*dt
    X=x[:,None]; T=t[None,:]; k=2*np.pi*fftfreq(n,dx)[:,None]; q=2*np.pi*fftfreq(2*n,dt)[None,:]
    h=L/steps; z=(np.arange(steps)+.5)*h
    Hp=np.exp(-1j*h*(D*k*k+E*q*q)/4); Hb=np.exp(-1j*h*(d*k*k+e*q*q)/4)
    a=(X+1j*charge*T)*np.exp(-(X*X+T*T)/2)
    b0=np.exp(-X*X/(2*sx*sx)-T*T/(2*st*st)).astype(complex)
    na=np.sum(abs(a)**2); nb=np.sum(abs(b0)**2)
    cc=np.concatenate([np.asarray(p['centers'],float) for p in probes]); gg=np.concatenate([np.full(len(p['centers']),p['g']) for p in probes])
    b=np.broadcast_to(b0,(len(cc),*b0.shape)).copy()
    cs=np.linspace(z0-.15,z0+.15,121); J=np.zeros(len(cs)); M=[]; peaks=[]
    for zz in z:
        a=ifft2(fft2(a)*Hp); a*=np.exp(1j*gp*h/2*abs(a)**2); I=abs(a)**2
        a*=np.exp(1j*gp*h/2*I); a=ifft2(fft2(a)*Hp)
        if moments:
            S=sx*sx+d*d*zz*zz/sx**2; W=st*st+e*e*zz*zz/st**2
            w=2*x/S*np.exp(-x*x/S)/np.sqrt(np.pi*S)*dx; f=w@I
            M.append(np.sum(t*f)*dt); peaks.append(I.max()); m=u*(cs-zz)
            J+=h*(np.exp(-(t[None,:]-m[:,None])**2/W)@f)*dt/np.sqrt(np.pi*W)
        m=u*(cc-zz)
        V=ifft(fft(I,axis=-1)[None,:,:]*np.exp(1j*q[None,:,:]*m[:,None,None]),axis=-1).real
        b=ifft2(fft2(b)*Hb); b*=np.exp(1j*gg[:,None,None]*h*V); b=ifft2(fft2(b)*Hb)
    B=fft2(b); power=abs(B)**2
    p=np.sum(k*power,axis=(-2,-1))/np.sum(power,axis=(-2,-1))
    norms=np.sum(abs(b)**2,axis=(-2,-1))/nb-1
    out=dict(physical=phys,gp=gp,n=n,steps=steps,domain=domain,charge=charge,u=u,linear_leading_root=z0,pump_norm_drift=float(np.sum(abs(a)**2)/na-1),probes=[])
    if moments:
        r=brentq(CubicSpline(z,M).derivative(),cs[0],cs[-1]); ri=brentq(CubicSpline(cs,J),cs[0],cs[-1])
        out.update(momentroot=r,bornroot=ri,phase=float(gp*h*np.sum(np.asarray(peaks)[z<ri])),peak=float(max(peaks)))
    i=0
    for spec in probes:
        j=i+len(spec['centers']); c=cc[i:j]; pp=p[i:j]
        record=dict(g=spec['g'],centers=c.tolist(),momenta=pp.tolist(),norm_drift=norms[i:j].tolist())
        if len(c)==3:
                                                                     
            roots=np.polynomial.Polynomial.fit(c,pp,2).roots()
            valid=[float(v.real) for v in roots if abs(v.imag)<1e-8 and c[0]<=v.real<=c[-1]]
            record['bracketed']=bool(pp[0]*pp[-1]<=0)
            record['root']=valid[0] if len(valid)==1 and record['bracketed'] else None
        else:
            alpha=1+sx*sx; eta=D*D+d*d/sx**2
            leading=-charge*spec['g']*(E-D)*np.sqrt(np.pi)*(alpha-2*eta*c[0]**2)/(u*u*(alpha+eta*c[0]**2)**2.5)
            record.update(linear_leading=float(leading),wave_over_linear_leading=float(pp[0]/leading))
        out['probes'].append(record); i=j
    return out

def triple(g,center,delta=.003): return dict(g=g,centers=[center-delta,center,center+delta])

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--section',choices=['all','table','dimensionless','physical','signal','smoke'],default='all')
    ap.add_argument('--output',type=Path,default=Path('p2_results.jsonl'))
    args=ap.parse_args(); print('Python',platform.python_version(),'NumPy',np.__version__,'SciPy',scipy.__version__,flush=True)
    with args.output.open('w') as f:
        def save(label,record):
            row=dict(test=label,**record); s=json.dumps(row,allow_nan=False); f.write(s+'\n'); f.flush(); print(s,flush=True); return record
        if args.section=='smoke':
            save('smoke_NOT_PUBLICATION_RESOLUTION',run(False,1.,[triple(1.,.76016,.02)],n=32,steps=50)); return
        if args.section in ('all','table'):
            for gp in [0.,.1,.5,1.]:
                save('table3',run(False,gp,[triple(g,c) for p,g,c in TABLE if p==gp]))
        for phys,name,center in [(False,'dimensionless',.76016),(True,'physical',.44734)]:
            if args.section not in ('all',name): continue
            cases=[('baseline',96,500,1.,.003,1),('grid',144,500,1.,.003,1),('step',96,1000,1.,.003,1),('combined',144,1000,1.,.003,1),('domain',144,500,1.5,.003,1),('charge_minus',96,500,1.,.003,-1)]
            base=None
            for label,n,steps,domain,delta,charge in cases:
                r=save(name+'_'+label,run(phys,1.,[triple(1.,center,delta)],n,steps,domain,charge))
                pr=r['probes'][0]
                if label=='baseline': base=pr
                elif label=='charge_minus': save(name+'_reflection_difference',dict(max_abs_momentum_sum=float(np.max(abs(np.array(base['momenta'])+np.array(pr['momenta']))))))
                else: save(name+'_'+label+'_difference',dict(root_difference=None if pr['root'] is None or base['root'] is None else pr['root']-base['root']))
            if base['root'] is None: raise RuntimeError('Baseline root not bracketed; inspect output.')
                                                                                    
            c=base['root']
            r=save(name+'_interpolation',run(phys,1.,[triple(1.,c,.003),triple(1.,c,.0003)],moments=False))
            a,b=[p['root'] for p in r['probes']]
            save(name+'_interpolation_difference',dict(root_difference=None if a is None or b is None else b-a))
        if args.section in ('all','signal'):
            for gp,g in [(1.,1.),(0.,.01)]:
                for n,steps in [(96,500),(144,1000)]:
                    save('physical_signal',run(True,gp,[dict(g=g,centers=[.7675])],n,steps,moments=False))

if __name__=='__main__': main()
