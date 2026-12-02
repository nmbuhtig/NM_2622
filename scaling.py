                                                                   
import numpy as np
from scipy.optimize import brentq
from benchmark import sim,born
res=[]
for u,steps in [(8,500),(16,500),(32,1000),(64,2000)]:
 c=brentq(lambda c:born(c,u,0),.6,.85)
 p,e=sim(c,u,0,.1,96,steps); p2,e2=sim(c,u,0,.1,96,2*steps)
 res.append(p); print('u',u,'root',c,'residual',p,'halved step',p2,'rel change',abs(p2/p-1),'norm drift',e,flush=True)
print('local exponents',[np.log2(a/b) for a,b in zip(res,res[1:])])
