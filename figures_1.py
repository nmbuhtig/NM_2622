import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad
from pathlib import Path
from benchmark import sim,born
p=Path(__file__).resolve().parent
plt.rcParams.update({'font.size':10,'figure.figsize':(5.7,3.2)})
                                         
def impulse(c,u,s,dx):
 def f(z):
  a=1+s*s+(1+dx*dx/s**2)*z*z; b=1.5*(1+z*z); m=u*(c-z)
  return -0.4*z*m*np.exp(-m*m/b)/(a*b)**1.5
 return quad(f,0,2.5,epsabs=1e-13)[0]
xi=np.linspace(.25,1.45,100)
law=lambda c:(1-2*c*c)/(1+c*c)**2.5
fig,ax=plt.subplots(1,2,figsize=(9.0,3.3))
                                                       
ax[0].plot(xi,law(xi),'k-',label='Asymptotic law')
for s,dx in [(.70710678,.5),(1,1),(.8,2)]:
 a=1+s*s; eta=1+dx*dx/s**2; le=np.sqrt(a/eta); u=64
 vals=[impulse(c*le,u,s,dx)*u*u*a**1.5/(.2*np.sqrt(np.pi)) for c in xi]
 ax[0].plot(xi,vals,'--',label=f'$s_X$={s:.2f}, $d_X$={dx:g}')
ax[0].axhline(0,color='gray',lw=.7)
ax[0].set_xlabel(r'$Z_c/L_{eff}$'); ax[0].set_ylabel('Normalized impulse')
ax[0].legend(fontsize=8); ax[0].set_title('(a) $u=64$',fontsize=10)
                                                             
s,dx=.70710678,.5; a=1+s*s; eta=1+dx*dx/s**2; le=np.sqrt(a/eta)
for u,st in [(8,':'),(16,'-'),(32,'-'),(64,'-')]:
 nrm=u*u*a**1.5/(.2*np.sqrt(np.pi))
 vals=[u*u*(impulse(c*le,u,s,dx)*nrm-law(c)) for c in xi]
 ax[1].plot(xi,vals,st,label=f'$u$={u}')
                                                                      
hz=lambda z:z*1.5*(1+z*z)/(a+eta*z*z)**1.5; d=1e-3
d3=lambda z:(hz(z+2*d)-2*hz(z+d)+2*hz(z-d)-hz(z-2*d))/(2*d**3)
ax[1].plot(xi,[a**1.5/4*d3(c*le) for c in xi],'k--',label='$n=3$ term')
ax[1].axhline(0,color='gray',lw=.7)
ax[1].set_xlabel(r'$Z_c/L_{eff}$'); ax[1].set_ylabel(r'$u^2\times$(impulse $-$ law)')
ax[1].legend(fontsize=8); ax[1].set_title(r'(b) $s_X$=0.71, $d_X$=0.5',fontsize=10)
fig.tight_layout(); fig.savefig(p/'collapse.pdf'); plt.close(fig)
from scipy.optimize import brentq
for u in [16,32]:
 c=brentq(lambda c:born(c,u,0),.6,.85); zz=np.linspace(c-.08,c+.08,100)
 plt.plot(zz,[1e6*.1*born(z,u,0) for z in zz],label=f'Born, u={u}')
 pts=[c-.02,c,c+.02]; pp=[sim(z,u,0,.1)[0]*1e6 for z in pts];plt.scatter(pts,pp,label=f'Wave, u={u}',marker='o' if u==16 else 's')
plt.axhline(0,color='gray',lw=.7);plt.xlabel(r'$Z_c$');plt.ylabel(r'$10^6\Delta P_X$');plt.legend(fontsize=8);plt.tight_layout();plt.savefig(p/'reversal.pdf');plt.close()