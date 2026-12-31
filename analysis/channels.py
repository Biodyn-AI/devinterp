"""Form direction observations from weight snapshots before stripping the snapshots.

The public inputs already contain these derived arrays. This function documents
the preprocessing and is also usable on new observations with the same shapes.
"""
import numpy as np

def channels(weights, rates, directions):
    """weights: 5 by K. rates: 4. directions: 4 by K. Raw dtypes must agree."""
    assert weights.shape==(5,directions.shape[1]) and directions.shape[0]==4
    assert weights.dtype==directions.dtype and rates.shape==(4,)
    w=weights.astype('d')
    u=directions.astype('d')
    lr=rates.astype('d')[:,None]
    def f32(x):
        return x.astype('f').astype('d')
    def increments(x):
        return ((1-.01*lr)*x[:-1]-x[1:])/lr
    if weights.dtype==np.float64:
        return {'W64':increments(w),'W32':increments(f32(w))}
    assert weights.dtype==np.float32
    return {'W32':increments(w),
            'shrunk':(f32(w[:-1]*f32(1-.01*lr))-w[1:])/lr,
            'delta':f32(lr*(u+.01*w[:-1]))/lr-.01*w[:-1]}
