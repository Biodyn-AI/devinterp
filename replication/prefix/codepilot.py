"""Development only. Check random task permutations before committing to a design."""
from task import make,pools,step,batch,forward_tasks
import numpy as np,time,torch
for width,lr in [(24,.009),(24,.005),(32,.009),(16,.009)]:
    for i in range(5):
        t=time.monotonic()
        model=make(318414+i,width,lr)
        train,test=pools()[0]
        rng=np.random.default_rng(71311+3*i)
        code=torch.from_numpy(rng.random((4,16)).argsort(1))
        def prompts(data,count):
            x,y=batch(data,rng,count)
            return x,code[x[:,-1]-16,y]
        panel=prompts(test,64)
        trajectory=[]
        for j in range(257):
            if j%4==0: trajectory.append(forward_tasks(model[0],panel))
            step(*model,prompts(train,12))
        x=np.stack(trajectory)
        hit=(x[:,0]>=.85)
        steady=hit[:-2]&hit[1:-1]&hit[2:]
        print(width,lr,i,'runtime',round(time.monotonic()-t,2),'means @24..120',
              x[[6,10,14,20,30],0].mean(1).round(2),'steady dates',
              np.where(steady.any(0),4*(steady.argmax(0)+2),260),flush=True)
