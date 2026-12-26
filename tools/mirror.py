"""Generate a reflection in the v4 PCA subspace using its vertex correspondence."""
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[1]
with np.load(root/"models/v4_0/shape/gnm_head.npz",allow_pickle=False) as model:
    mirror=model["mirror_indices"]
    assert len(mirror)==17821 and np.array_equal(mirror[mirror],np.arange(len(mirror)))
    np.save(root/'gnmstudio/mirror_vertices.npy',mirror.astype('<u2'),allow_pickle=False)
    b=model["expression_basis"].astype(np.float64)
    raw=b.reshape(383,-1)
    reflected=(b[:,model["mirror_indices"],:]*[-1,1,1]).reshape(383,-1)
    gram=raw@raw.T
    c=reflected@raw.T
    # In whitened coordinates the closest orthogonal reflection is the sign
    # of this real symmetric operator. Applying it twice restores the input.
    L=np.linalg.cholesky(gram)
    Z=np.linalg.inv(L)
    vals,U=np.linalg.eigh(Z@c@Z.T)
    mat=L@((U*np.where(vals<0,-1,1))@U.T)@Z
    print('vertex-space relative projection residual',np.linalg.norm(mat@raw-reflected)/np.linalg.norm(reflected))
    np.save(root/'gnmstudio/mirror_v4.npy',mat.astype(np.float32),allow_pickle=False)
