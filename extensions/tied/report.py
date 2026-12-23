import numpy as np
x=np.genfromtxt('trials.csv',delimiter=',',names=True)
assert len(x)==180
for b in (2,3,4):
    data=x[x['b']==b].reshape(12,5)
    print('b',b,'max pre-gap',np.max(data['common']))
    for col in ['smallest','record','next','twice','four','shifted']:
        y=data[col]
        slopes=np.polyfit(np.log(data[0,1:]['eta']),np.log(y[:,1:].T),1)[0]
        print(col,'median slope',round(np.median(slopes),4),'step 2^-10 median','%.3e'%np.median(y[:,-1]))
    for col in ['rel_state','rel_next']:
        print(col,'median/max','%.4g %.4g'%(np.median(data[:,0][col]),np.max(data[:,0][col])))
    print('median four/next ratio at smallest eta',np.median(data[:,-1]['four']/data[:,-1]['next']))

