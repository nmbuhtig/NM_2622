import numpy as np
from scipy.special import roots_laguerre
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.fft import fft2,ifft2,fftfreq
nodes,weights=roots_laguerre(40)
def force(z,c,u,r):
 A=1.5+1.5*z*z; m=u*(c-z); t=m-r*nodes if r else np.array([m]); w=weights if r else np.array([1.]);return -4*z*np.dot(w,t*np.exp(-t*t/A))/A**3
def born(c,u,r):return quad(force,0,1.4,args=(c,u,r),epsabs=1e-12)[0]
def sim(c,u,r,g,n=96,steps=500):
 x=np.arange(-n//2,n//2)*20/n; t=np.arange(-n,n)*32/(2*n); X=x[:,None]; T=t[None,:]; k=2*np.pi*fftfreq(n,20/n)[:,None]; q=2*np.pi*fftfreq(2*n,32/(2*n))[None,:]; h=1.4/steps
 H=np.exp(-1j*h*(.5*k*k-.5*q*q)/4); b=np.exp(-X*X-T*T).astype(complex); norm=np.sum(abs(b)**2)
 for j in range(steps):
  z=(j+.5)*h; A=1+z*z; m=t+u*(c-z); ts=m[:,None]-r*nodes[None,:] if r else m[:,None]; w=weights if r else np.array([1.]); e=np.exp(-ts*ts/A); e0=e@w; e1=(ts*e)@w; e2=(ts*ts*e)@w
  V=np.exp(-X*X/A)/A**2*(X*X*e0[None,:]+e2[None,:]-4*z/A*X*e1[None,:]); b=ifft2(fft2(b)*H); b*=np.exp(1j*g*h*V); b=ifft2(fft2(b)*H)
 B=fft2(b); p=np.sum(k*abs(B)**2)/np.sum(abs(B)**2); return p, np.sum(abs(b)**2)/norm-1
if __name__=='__main__':
 for u in [16,32]:
  for r in [0,.5]:
   c=brentq(lambda c:born(c,u,r),.6,.85); print('root born',u,r,c,flush=True)
   for cc in [c-.02,c,c+.02]:
    p,e=sim(cc,u,r,.1); print(u,r,cc,.1*born(cc,u,r),p,e,flush=True)
 for g in [.05,.2]:
  c=brentq(lambda c:born(c,16,.5),.6,.85); print('g test',g,sim(c,16,.5,g),flush=True)
 print('refine',sim(c,16,.5,.1,144,1000),flush=True)
