import numpy as np
from scipy.fft import fft2,ifft2,fft,ifft,fftfreq
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.integrate import cumulative_trapezoid
import sys
n=int(sys.argv[1]) if len(sys.argv)>1 else 96
steps=int(sys.argv[2]) if len(sys.argv)>2 else 500
phys=len(sys.argv)>3 and sys.argv[3]=='phys'
D=1.; E=-.09 if phys else -1.; d=2.023 if phys else .5; e=-.0334 if phys else -.5; sx=1. if phys else 2**-.5; st=sx; L=1.4; u=14.3 if phys else 16.; z0=( (1+sx*sx)/(2*(1+d*d/sx**2)))**.5
x=np.arange(-n//2,n//2)*20/n; t=np.arange(-n,n)*32/(2*n); X=x[:,None]; T=t[None,:]; dx=x[1]-x[0]; dt=t[1]-t[0]; k=2*np.pi*fftfreq(n,dx)[:,None]; q=2*np.pi*fftfreq(2*n,dt)[None,:]; h=L/steps; z=(np.arange(steps)+.5)*h
Hp=np.exp(-1j*h*(D*k*k+E*q*q)/4); Hb=np.exp(-1j*h*(d*k*k+e*q*q)/4)
a0=(X+1j*T)*np.exp(-(X*X+T*T)/2); b0=np.exp(-X*X/(2*sx*sx)-T*T/(2*st*st)).astype(complex)
cs=np.linspace(z0-.15,z0+.15,121); gps=[0,.025,.05,.1,.25,.5,1.] if not phys else [0,.1,.5,1.]
for gp in gps:
 a=a0.copy(); M=[]; peaks=[]; J=np.zeros(len(cs)); Is=[]
 for zz in z:
  a=ifft2(fft2(a)*Hp); a*=np.exp(1j*gp*h/2*abs(a)**2); I=abs(a)**2; Is.append(I); a*=np.exp(1j*gp*h/2*I); a=ifft2(fft2(a)*Hp)
  S=sx*sx+d*d*zz*zz/sx**2; W=st*st+e*e*zz*zz/st**2; w=2*x/S*np.exp(-x*x/S)/np.sqrt(np.pi*S)*dx; f=w@I; M.append(np.sum(t*f)*dt); peaks.append(I.max()); m=u*(cs-zz); J+=h*(np.exp(-(t[None,:]-m[:,None])**2/W)@f)*dt/np.sqrt(np.pi*W)
 spl=CubicSpline(z,M); r=brentq(spl.derivative(),z0-.15,z0+.15); j=CubicSpline(cs,J); ri=brentq(j,cs[0],cs[-1]); phase=gp*h*np.sum(np.array(peaks)[z<ri]); print('pump',gp,'momentroot',r,'bornroot',ri,'phase',phase,'peak',max(peaks),'normerr',np.sum(abs(a)**2)/np.sum(abs(a0)**2)-1,flush=True)
 if gp not in ([0,.1,.5,1.] if phys else [0,.1,.5,1.]):continue
                                                                               
 for g in sorted(set([.1,gp])-{0}):
  cc=ri+np.array([-.02,0,.02]); b=np.broadcast_to(b0,(3,*b0.shape)).copy(); nb=np.sum(abs(b0)**2)
  for zz,I in zip(z,Is):
   m=u*(cc-zz); V=ifft(fft(I,axis=-1)[None,:,:]*np.exp(1j*q[None,:,:]*m[:,None,None]),axis=-1).real
   b=ifft2(fft2(b)*Hb); b*=np.exp(1j*g*h*V); b=ifft2(fft2(b)*Hb)
  B=fft2(b); p=np.sum(k*abs(B)**2,axis=(-2,-1))/np.sum(abs(B)**2,axis=(-2,-1)); poly=np.polynomial.Polynomial.fit(cc,p,2); roots=poly.roots(); rr=[v.real for v in roots if abs(v.imag)<1e-8 and cc[0]<=v.real<=cc[-1]]; print('wave',gp,g,'c',cc,'p',p,'root',rr,'normerr',max(abs(np.sum(abs(b)**2,axis=(-2,-1))/nb-1)),flush=True)
