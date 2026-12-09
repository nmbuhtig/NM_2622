                                                                                    
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import argparse, csv, platform
from pathlib import Path
import numpy as np
import scipy
from scipy.optimize import brentq
from benchmark import sim, born


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--u', type=int, nargs='+', choices=[8,16,32,64], default=[8,16,32,64])
    ap.add_argument('--output', type=Path, default=Path('p1_results.csv'))
    args = ap.parse_args()
    print('Python',platform.python_version(),'NumPy',np.__version__,'SciPy',scipy.__version__,flush=True)
    target = -11*np.pi/216
    print('Analytical limit',target,flush=True)
    fields = ['u','root','g_abs','n','steps','p_plus','p_minus','norm_plus','norm_minus','Q_sym','Q_plus','Q_odd','relative_limit_error']
    with args.output.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader()
        for u in args.u:
            steps={8:500,16:500,32:1000,64:2000}[u]
            c=brentq(lambda c:born(c,u,0),.6,.85,xtol=1e-14)
            baseline=[]
            for g, ns in [(0.05,steps),(0.1,steps),(0.2,steps),(0.1,2*steps)]:
                p,e=sim(c,u,0,g,96,ns); pm,em=sim(c,u,0,-g,96,ns)
                q=u**3*(p+pm)/(2*g*g)
                row=dict(u=u,root=c,g_abs=g,n=96,steps=ns,p_plus=p,p_minus=pm,norm_plus=e,norm_minus=em,Q_sym=q,Q_plus=u**3*p/g**2,Q_odd=u**3*(p-pm)/(2*g*g),relative_limit_error=abs(q/target-1))
                writer.writerow(row); f.flush(); print(row,flush=True)
                if ns==steps: baseline.append(q)
                else: print('relative step difference',abs(q/baseline[1]-1),flush=True)
            print('relative coupling spread',np.ptp(baseline)/abs(baseline[1]),'linear g^2 intercept (diagnostic)',np.polyfit(np.array([.05,.1,.2])**2,baseline,1)[1],flush=True)

if __name__=='__main__': main()
