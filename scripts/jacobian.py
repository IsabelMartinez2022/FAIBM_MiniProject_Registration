"""
The two Jacobian-determinant implementations used by the official code, 
using a displacement field of shape (3, D, H, W) in voxel units.

- jacdet_vxm: the official IXI function (IXI/TransMorph/utils.py,
  jacobian_determinant_vxm). 
- jacdet_l2r: the official OASIS / Learn2Reg function (OASIS/evaluation.py,
  jacobian_determinant). 

EXTRA: For the cross-dataset table: % |J| <= 0 computed with jacdet_vxm for both datasets.

"""
import numpy as np
import scipy.ndimage


def jacdet_vxm(disp):
    disp = disp.transpose(1, 2, 3, 0)
    volshape = disp.shape[:-1]
    # EXTRA: changed to np.meshgrid so we don't need the pystrum.pynd.ndutils library
    grid = np.stack(np.meshgrid(*[np.arange(s) for s in volshape], indexing='ij'), len(volshape))
    J = np.gradient(disp + grid)
    # 3D glow
    dx, dy, dz = J[0], J[1], J[2]
    # compute jacobian components
    Jdet0 = dx[..., 0] * (dy[..., 1] * dz[..., 2] - dy[..., 2] * dz[..., 1])
    Jdet1 = dx[..., 1] * (dy[..., 0] * dz[..., 2] - dy[..., 2] * dz[..., 0])
    Jdet2 = dx[..., 2] * (dy[..., 0] * dz[..., 1] - dy[..., 1] * dz[..., 0])
    return Jdet0 - Jdet1 + Jdet2


def jacobian_determinant(disp):
    disp = disp[np.newaxis]
    gradx = np.array([-0.5, 0, 0.5]).reshape(1, 3, 1, 1)
    grady = np.array([-0.5, 0, 0.5]).reshape(1, 1, 3, 1)
    gradz = np.array([-0.5, 0, 0.5]).reshape(1, 1, 1, 3)
    gradx_disp = np.stack([scipy.ndimage.correlate(disp[:, i], gradx, mode='constant', cval=0.0) for i in range(3)], axis=1)
    grady_disp = np.stack([scipy.ndimage.correlate(disp[:, i], grady, mode='constant', cval=0.0) for i in range(3)], axis=1)
    gradz_disp = np.stack([scipy.ndimage.correlate(disp[:, i], gradz, mode='constant', cval=0.0) for i in range(3)], axis=1)
    jacobian = np.concatenate([gradx_disp, grady_disp, gradz_disp], 0) + np.eye(3, 3).reshape(3, 3, 1, 1, 1)
    jacobian = jacobian[:, :, 2:-2, 2:-2, 2:-2]
    jacdet = jacobian[0, 0] * (jacobian[1, 1] * jacobian[2, 2] - jacobian[1, 2] * jacobian[2, 1]) -\
             jacobian[1, 0] * (jacobian[0, 1] * jacobian[2, 2] - jacobian[0, 2] * jacobian[2, 1]) +\
             jacobian[2, 0] * (jacobian[0, 1] * jacobian[1, 2] - jacobian[0, 2] * jacobian[1, 1])
    return jacdet


def sdlogj_l2r(disp):
    """Official Learn2Reg SDlogJ, including the '+3' shift and clipping from OASIS/evaluation.py."""
    return np.log((jacobian_determinant(disp) + 3).clip(1e-9, 1e9)).std()


def pct_nonpos(jacdet):
    return 100.0 * float(np.mean(jacdet <= 0))
