                                                                                                     
import os,sys,json,time
import numpy as np
from scipy.fft import fftn,ifftn,fft,ifft,fftfreq
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
W_=2
P={'bench':dict(D=1.,DT=-1.,d=.5,dT=-.5,s=2**-.5,u=16.,Zf=1.4),
   'fs':dict(D=1.,DT=-.09,d=2.023,dT=-.0334,s=1.,u=14.3,Zf=1.4)}
def run(case,n,nt,steps,ext,gp,g,cs,charge=1,scan=(.2,.9),xb=0.):
 p=P[case];D,DT,d,dT,s,u,Zf=[p[k] for k in('D','DT','d','dT','s','u','Zf')]
 dx=20*ext/n;dt=32*ext/nt;h=Zf/steps
 x=(np.arange(n)-n//2)*dx;t=(np.arange(nt)-nt//2)*dt
 X=x[:,None,None];Y=x[None,:,None];T=t[None,None,:]
 k=2*np.pi*fftfreq(n,dx);q=2*np.pi*fftfreq(nt,dt)
 K=k[:,None,None]**2+k[None,:,None]**2;Q=q[None,None,:]**2
 Hp=np.exp(-1j*h*(D*K+DT*Q)/4);Hb=np.exp(-1j*h*(d*K+dT*Q)/4)
 a=(X+1j*charge*T)*np.exp(-(X*X+Y*Y+T*T)/2)
 b0=np.exp(-((X-xb)**2+Y*Y+T*T)/(2*s*s)).astype(complex)
 na=np.sum(abs(a)**2);nb=np.sum(abs(b0)**2)
 F=lambda v:fftn(v,workers=W_);Fi=lambda v:ifftn(v,workers=W_)
 a=Fi(F(a)*Hp);bs=[Fi(F(b0)*Hb) for c in cs]
 z=(np.arange(steps)+.5)*h;M=[];sc=np.arange(scan[0],scan[1],.001);J=np.zeros_like(sc)
 t_start=time.time();every=max(1,steps//100)
 for j,zz in enumerate(z):
  if j%every==0 or j==steps-1:
   el=time.time()-t_start;fr=(j+1)/steps;eta=el/fr*(1-fr) if j>0 else 0
   sys.stderr.write('\r  %s n=%d nt=%d steps=%d  %5.1f%%  elapsed %6.0fs  remaining ~%6.0fs '%(case,n,nt,steps,100*fr,el,eta));sys.stderr.flush()
  I=abs(a)**2
  S=s*s+d*d*zz*zz/(s*s);W=s*s+dT*dT*zz*zz/(s*s)
  wx=2*x/S*np.exp(-x*x/S)*dx/np.sqrt(np.pi*S);wy=np.exp(-x*x/S)*dx/np.sqrt(np.pi*S)
  f=np.einsum('i,j,ijk->k',wx,wy,I,optimize=True)
  M.append(np.sum(t*f)*dt)
  J+=h*(np.exp(-(t[None,:]-u*(sc[:,None]-zz))**2/W)@f)*dt/np.sqrt(np.pi*W)
  FI=fft(I,axis=-1,workers=W_)
  for i,c in enumerate(cs):
   V=ifft(FI*np.exp(1j*q*u*(c-zz)),axis=-1,workers=W_).real
   bs[i]*=np.exp(1j*g*h*V);bs[i]=Fi(F(bs[i])*(Hb if j==steps-1 else Hb*Hb))
  a*=np.exp(1j*gp*h*I);a=Fi(F(a)*(Hp if j==steps-1 else Hp*Hp))
 sys.stderr.write('\n');sys.stderr.flush()
 dM=CubicSpline(z,M).derivative();zz_=np.linspace(scan[0],scan[1],400);v=dM(zz_)
 i0=np.where(np.sign(v[:-1])!=np.sign(v[1:]))[0];lead=brentq(dM,zz_[i0[0]],zz_[i0[0]+1]) if len(i0) else None
 Js=CubicSpline(sc,J);i1=np.where(np.sign(J[:-1])!=np.sign(J[1:]))[0]
 born=[brentq(Js,sc[i],sc[i+1]) for i in i1]
 mom=[];nrm=[]
 for b in bs:
  B=abs(F(b))**2;mom.append(float(np.sum(k[:,None,None]*B)/np.sum(B)));nrm.append(float(np.sum(abs(b)**2)/nb-1))
 out=dict(case=case,n=n,nt=nt,steps=steps,ext=ext,gp=gp,g=g,charge=charge,lead=lead,born=born,centers=list(cs),mom=mom,probe_norm=nrm,pump_norm=float(np.sum(abs(a)**2)/na-1))
 if len(cs)==3 and mom[0]*mom[2]<0:
  r=np.polynomial.Polynomial.fit(cs,mom,2).roots();r=[float(v.real) for v in r if abs(v.imag)<1e-9 and cs[0]<=v.real<=cs[2]];out['wave_root']=r[0] if len(r)==1 else None
 return out
if __name__=='__main__':
 a=sys.argv;t0=time.time()
 o=run(a[1],int(a[2]),int(a[3]),int(a[4]),float(a[5]),float(a[6]),float(a[7]),[float(v) for v in a[10:]],int(a[8]),xb=float(a[9]));o['xb']=float(a[9])
 o['sec']=round(time.time()-t0,1);print(json.dumps(o),flush=True)
