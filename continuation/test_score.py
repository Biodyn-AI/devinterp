"""Small examples to check path accounting, the time origin and the centered logit metric."""
import numpy as np
from score import compare

start = np.array([[1.,0.], [1.,0.]])
truth = np.array([[[0.,1.], [1.,0.]], [[1.,0.], [0.,1.]]])
same = compare(start, truth, truth + np.array([[4.], [-7.]]))
assert same['mae'] == 0 and same['paths'] == same['end'] == 2
assert same['changed'] == 2 and same['repeated'] == same['repeat_hits'] == 1
# A single missed intermediate flip changes the repeated path. Final choices agree.
one = truth.copy()
one[0,0] = [1.,0.]
miss = compare(start, truth, one)
assert miss['mae'] == 0.25 and miss['paths'] == 1 and miss['end'] == 2
assert miss['wrong'] == 1 and miss['repeated'] == 1 and miss['repeat_hits'] == 0
