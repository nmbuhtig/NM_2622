                                                                              
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.fft import fftn,ifftn,fftfreq
def force3(z,c,u):
 A=1.5+1.5*z*z; m=u*(c-z); return -4*z*m*np.exp(-m*m/A)/A**3/np.sqrt(A)
def born3(c,u):return quad(force3,0,1.4,args=(c,u),epsabs=1e-12)[0]
def sim3(c,u,g,n=64,nt=192,steps=500):
 x=np.arange(-n//2,n//2)*20/n; t=np.arange(-nt//2,nt//2)*32/nt
 X=x[:,None,None]; Y=x[None,:,None]; T=t[None,None,:]
 k=2*np.pi*fftfreq(n,20/n); q=2*np.pi*fftfreq(nt,32/nt)
 K2=k[:,None,None]**2+k[None,:,None]**2; Q2=q[None,None,:]**2; h=1.4/steps
 H=np.exp(-1j*h*(.5*K2-.5*Q2)/4); b=np.exp(-X*X-Y*Y-T*T).astype(complex)
 for j in range(steps):
  z=(j+.5)*h; A=1+z*z; m=T+u*(c-z)
  V=np.exp(-X*X/A-m*m/A)/A**2*(X*X+m*m-4*z/A*X*m)*np.exp(-Y*Y/A)/np.sqrt(A)
  b=ifftn(fftn(b)*H); b*=np.exp(1j*g*h*V); b=ifftn(fftn(b)*H)
 B=np.abs(fftn(b))**2; return np.sum(k[:,None,None]*B)/np.sum(B)
u=16; c=brentq(lambda c:born3(c,u),.45,.75)
print('3D first-order root',c,'asymptotic L_eff/sqrt(3)',1/np.sqrt(3),flush=True)
for cc in [c-.02,c,c+.02]:
 print('Zc',cc,'first order',.1*born3(cc,u),'wave',sim3(cc,u,.1),flush=True)
