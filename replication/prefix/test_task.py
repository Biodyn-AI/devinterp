import copy
import unittest
import numpy as np
import torch
from task import make, pools, batch, step, forward_tasks, record, continue_run

class TaskTest(unittest.TestCase):
    def test_partition(self):
        joined=torch.cat([p for pair in pools() for p in pair])
        self.assertEqual(len(torch.unique(joined,dim=0)),16**4)
        self.assertEqual(len(joined),16**4)

    def test_label_and_batch(self):
        tokens,target=batch(pools()[0][0],np.random.default_rng(42),12)
        self.assertEqual(tokens.shape,(48,5))
        self.assertTrue(torch.equal(tokens[:,-1],16+torch.arange(4).repeat(12)))
        self.assertTrue(torch.equal(target,tokens[torch.arange(48),tokens[:,-1]-16]))

    def test_motion_and_replay(self):
        train,test=pools()[0]
        state=make(813,24)
        net,opt=state
        before=copy.deepcopy(net.state_dict())
        rng=np.random.default_rng(912)
        per=step(net,opt,batch(train,rng,12))
        self.assertEqual(per.shape,(4,))
        for k,w in net.named_parameters():
            self.assertTrue(w.requires_grad and not torch.equal(before[k],w),k)
        restored=copy.deepcopy(state)
        a=continue_run(state,(train,test),817,12)
        b=continue_run(restored,(train,test),817,12)
        np.testing.assert_array_equal(a,b)
        self.assertEqual(a.shape,(4,2,4)) # cut, then +4,+8,+12

    def test_sensor(self):
        signal=np.ones((24,4))
        a=record(signal,0); b=record(signal,1)
        self.assertEqual(a.shape,(6,4))
        np.testing.assert_array_equal(a,record(signal,0))
        self.assertGreater(abs(a-b).mean(),0)
        np.testing.assert_allclose(a*100,np.rint(a*100))
