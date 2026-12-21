"""Post-lock integrity checks. No target updates are made."""
import shutil
import tempfile
import subprocess
import sys
import unittest
from pathlib import Path
import numpy as np

class ArchiveTest(unittest.TestCase):
    def test_isolated_replay(self):
        for lock in ('design','lock','outputs'):
            subprocess.run(['shasum','-a','256','-c','--quiet',lock+'.sha256'],check=True)
        with tempfile.TemporaryDirectory(dir='.') as tmp:
            for name in ('forecast.py','donors.npz','logs-2.npz','logs-3.npz'):
                shutil.copyfile(name,Path(tmp)/name)
            subprocess.run([sys.executable,'-I','-B','forecast.py'],cwd=tmp,check=True)
            self.assertEqual(Path('frozen.npz').read_bytes(),(Path(tmp)/'frozen.npz').read_bytes())
            for name in ('grade.py','out-2.npz','out-3.npz'):
                shutil.copyfile(name,Path(tmp)/name)
            scores=subprocess.check_output([sys.executable,'-B','grade.py'],cwd=tmp)
            self.assertEqual(Path('scores.log').read_bytes(),scores)

    def test_reported_equation(self):
        x=np.concatenate([np.load(f'logs-{j}.npz')['logs'][:,-1,:] for j in (2,3)])/100
        m=x.mean(1,keepdims=True)
        expected=103.0546875+70.3998409743891*(m-2.62904296875)+46.426988162109794*(x-m)
        np.testing.assert_allclose(np.load('frozen.npz')['point'][:,2],expected,atol=1.e-10,rtol=0)

    def test_checkpoint_motion(self):
        import torch
        from generate import setup
        for group,n in [(2,128),(3,64)]:
            saved=torch.load(f'private-{group}.pt',map_location='cpu',weights_only=True)
            self.assertEqual(len(saved),n)
            for i,(weights,opt) in enumerate(saved):
                (net,_),_=setup(group,i)
                for key,w in net.named_parameters():
                    self.assertTrue(w.requires_grad and not torch.equal(w,weights[key]),(i,key))
                self.assertEqual({int(state['step']) for state in opt['state'].values()},{32})
            print('depth',group,'parameters',sum(w.numel() for w in net.parameters()))

if __name__=='__main__':unittest.main()
