import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.fft import fftn,ifftn,fftfreq

def born(c,u,r):
 def f(z):
  A=1.5*(1+z*z); m=u*(c-z)
  return -4*z*m*np.exp(-m*m/A)/A**3/np.sqrt(1.5*(1+r*z*z))
 return quad(f,0,1.4,epsabs=1e-13)[0]
def sim(c,r,n,nt,steps,extent=1,g=.1):
 dx=20*extent/n; dt=32*extent/nt
 x=(np.arange(n)-n//2)*dx; t=(np.arange(nt)-nt//2)*dt
 X=x[:,None,None]; Y=x[None,:,None]; T=t[None,None,:]
 k=2*np.pi*fftfreq(n,dx); q=2*np.pi*fftfreq(nt,dt); h=1.4/steps
 H=np.exp(-1j*h*(.5*(k[:,None,None]**2+np.sqrt(r)*k[None,:,None]**2)-.5*q[None,None,:]**2)/4); H2=H*H
 b=np.exp(-X*X-Y*Y-T*T).astype(complex); b=ifftn(fftn(b)*H)
 for j in range(steps):
  z=(j+.5)*h; A=1+z*z; Ay=1+r*z*z; m=T+16*(c-z)
  V=np.exp(-X*X/A-m*m/A)/A**2*(X*X+m*m-4*z/A*X*m)*np.exp(-Y*Y/Ay)/np.sqrt(Ay)
  b*=np.exp(1j*g*h*V); b=ifftn(fftn(b)*(H if j==steps-1 else H2))
 B=abs(fftn(b))**2; return np.sum(k[:,None,None]*B)/np.sum(B)
if __name__=='__main__':
 for r in [0,.0625,.25,1,4]:
  print('quadrature',r,1/np.sqrt(1+np.sqrt(1+3*r)),*[brentq(lambda c:born(c,u,r),.25,.85) for u in [8,16,32,64]],flush=True)
 c=brentq(lambda c:born(c,16,1),.45,.75)
 for n,nt,steps,ext in [(32,96,250,1),(48,144,250,1),(48,144,500,1)]:
  print('wave',n,nt,steps,ext,sim(c,1,n,nt,steps,ext),flush=True)
