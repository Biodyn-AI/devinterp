import copy
import unittest
import numpy as np
import torch
from generate import setup,prefix,branch,restore,fields
from task import batch,pools

class GenerationTest(unittest.TestCase):
    def test_codebook_and_architecture(self):
        for group,depth in ((1,2),(2,2),(3,3)):
            state,code=setup(group,4)
            self.assertEqual(len(state[0].layers),depth)
            for row in code:
                np.testing.assert_array_equal(row.sort().values,torch.arange(16))
            rng=np.random.default_rng(42)
            x,y=batch(pools()[group][0],rng,12,code)
            q=x[:,-1]-16
            np.testing.assert_array_equal(y,code[q,x[torch.arange(48),q]])

    def test_resume_and_fresh_futures(self):
        public,state=prefix(1,5)
        self.assertEqual(public.shape,(8,4))
        self.assertEqual(public.dtype,np.int16)
        a=branch(restore(copy.deepcopy(state),1,5),1,5,333,12)
        b=branch(restore(copy.deepcopy(state),1,5),1,5,333,12)
        c=branch(restore(copy.deepcopy(state),1,5),1,5,335,12)
        np.testing.assert_array_equal(a,b)
        self.assertFalse(np.array_equal(a,c))
        self.assertEqual(a.shape,(4,2,4))

    def test_independent_keys(self):
        keys=[key for g,n in [(1,256),(2,128),(3,64)] for i in range(n) for key in fields(g,i)]
        self.assertEqual(len(keys),len(set(keys)))
