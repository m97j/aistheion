"""Image-only static and two-frame free-motion forecasts with a T-shape prior.

No case labels, native state, initial-origin table or future images are accepted.
Forecast columns are center-of-mass x/y, angle, body-origin x/y.
"""
import numpy as np
from .contact_push import visible_tee_pose
from ..environments.task_information import checked_image


class MissingVisualPose(ValueError):
    pass


def visual_com_pose(rgb):
    pose=visible_tee_pose(checked_image(rgb))
    if pose is None:raise MissingVisualPose("visible T silhouette unavailable")
    angle=float(pose["angle"])
    com=pose["origin"]+pose["rotation"]@np.array([0.,45.])
    return com,angle


def _offsets(offsets):
    a=np.asarray(offsets)
    if a.ndim!=1 or not len(a) or a.dtype.kind not in "fiu" or not np.isfinite(a).all() or np.any(a<=0):
        raise ValueError("positive finite forecast offsets required")
    return a.astype(np.float64,copy=True)


def _forecast(com,angle,velocity,omega,offsets):
    times=_offsets(offsets)
    xy=com[None,:]+times[:,None]*velocity[None,:]
    angles=angle+times*omega
    origin=xy-np.stack((-45*np.sin(angles),45*np.cos(angles)),axis=-1)
    return np.column_stack((xy,angles,origin))


def static_forecast(rgb,offsets):
    com,angle=visual_com_pose(rgb)
    return _forecast(com,angle,np.zeros(2),0.,offsets)


def motion_forecast(first_rgb,last_rgb,elapsed,offsets):
    if type(elapsed) not in (float,int) or not np.isfinite(elapsed) or elapsed<=0:
        raise ValueError("positive finite observed interval required")
    first,theta0=visual_com_pose(first_rgb)
    last,theta1=visual_com_pose(last_rgb)
    velocity=(last-first)/elapsed
    omega=((theta1-theta0+np.pi)%(2*np.pi)-np.pi)/elapsed
    return _forecast(last,theta1,velocity,omega,offsets)
