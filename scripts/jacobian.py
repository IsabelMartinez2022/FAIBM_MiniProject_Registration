"""
The two Jacobian-determinant implementations used by the official code, in one
place, so that BOTH datasets can be scored with BOTH functions.

- jacdet_vxm: the official IXI function (IXI/TransMorph/utils.py,
  jacobian_determinant_vxm). np.gradient, no border cropping.
- jacdet_l2r: the official OASIS / Learn2Reg function (OASIS/evaluation.py,
  jacobian_determinant). Central differences with zero padding, then the
  2-voxel border is cropped.

Both are copied without changing the maths. For the cross-dataset table, report
% |J| <= 0 computed with ONE of them (we use jacdet_vxm) for both datasets.

Input for both: displacement field of shape (3, D, H, W) in voxel units.
"""
import numpy as np
import scipy.ndimage


def jacdet_vxm(disp):
    disp = disp.transpose(1, 2, 3, 0)
    volshape = disp.shape[:-1]
    grid = np.stack(np.meshgrid(*[np.arange(s) for s in volshape], indexing='ij'), len(volshape))
    J = np.gradient(disp + grid)
    dx, dy, dz = J[0], J[1], J[2]
    Jdet0 = dx[..., 0] * (dy[..., 1] * dz[..., 2] - dy[..., 2] * dz[..., 1])
    Jdet1 = dx[..., 1] * (dy[..., 0] * dz[..., 2] - dy[..., 2] * dz[..., 0])
    Jdet2 = dx[..., 2] * (dy[..., 0] * dz[..., 1] - dy[..., 1] * dz[..., 0])
    return Jdet0 - Jdet1 + Jdet2


def jacdet_l2r(disp):
    disp = disp[np.newaxis]
    gradx = np.array([-0.5, 0, 0.5]).reshape(1, 3, 1, 1)
    grady = np.array([-0.5, 0, 0.5]).reshape(1, 1, 3, 1)
    gradz = np.array([-0.5, 0, 0.5]).reshape(1, 1, 1, 3)
    gx = np.stack([scipy.ndimage.correlate(disp[:, i], gradx, mode='constant', cval=0.0) for i in range(3)], axis=1)
    gy = np.stack([scipy.ndimage.correlate(disp[:, i], grady, mode='constant', cval=0.0) for i in range(3)], axis=1)
    gz = np.stack([scipy.ndimage.correlate(disp[:, i], gradz, mode='constant', cval=0.0) for i in range(3)], axis=1)
    jac = np.concatenate([gx, gy, gz], 0) + np.eye(3, 3).reshape(3, 3, 1, 1, 1)
    jac = jac[:, :, 2:-2, 2:-2, 2:-2]
    return (jac[0, 0] * (jac[1, 1] * jac[2, 2] - jac[1, 2] * jac[2, 1])
            - jac[1, 0] * (jac[0, 1] * jac[2, 2] - jac[0, 2] * jac[2, 1])
            + jac[2, 0] * (jac[0, 1] * jac[1, 2] - jac[0, 2] * jac[1, 1]))


def sdlogj_l2r(disp):
    """Official Learn2Reg SDlogJ, including the '+3' shift and clipping from OASIS/evaluation.py."""
    return np.log((jacdet_l2r(disp) + 3).clip(1e-9, 1e9)).std()


def pct_nonpos(jacdet):
    return 100.0 * float(np.mean(jacdet <= 0))
