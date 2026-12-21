"""Distinct development strings and seeds for setting the observation window."""
from task import make,pools,continue_run
import numpy as np,time
for width,lr in [(24,.009),(24,.005),(32,.009)]:
    for i in range(4):
        t=time.monotonic()
        model=make(318414+i,width,lr)
        x=continue_run(model,pools()[0],71311+3*i,160)
        hit=(x[:,0]>=.85)
        steady=hit[:-2]&hit[1:-1]&hit[2:]
        print(width,lr,i,'runtime',round(time.monotonic()-t,2),'means @24..120',
              x[[6,10,14,20,30],0].mean(1).round(2),'steady dates',
              np.where(steady.any(0),4*(steady.argmax(0)+2),164),flush=True)
