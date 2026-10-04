"""Fill-aware preprocessing for the native-render visual feedback reference.

The pinned renderer uses the nominal block color at polygon borders and 1.2
times that color inside polygons. Both are actor-visible appearance, not
privileged state. The original controller and its results remain unchanged.
"""
import numpy as np
from .visual_push import BLOCK_RGB, block_pixels, visual_push_command


def filled_block_image(rgb):
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[0] != 3 or rgb.dtype != np.uint8 or min(rgb.shape[1:]) < 8:
        raise ValueError("expected CHW uint8 RGB image")
    palette = np.stack((BLOCK_RGB, np.minimum(1.2*BLOCK_RGB,255)))
    distance = np.linalg.norm(rgb.astype(np.float64)[None]-palette[:,:,None,None],axis=1)
    mask = distance.min(0) <= 25
    result = np.full_like(rgb,255)
    result[:,mask] = BLOCK_RGB.astype(np.uint8)[:,None]
    return result


def visual_push_filled_command(rgb, proprio, goal_rgb):
    """Original translation controller, with both native border and fill colors."""
    return visual_push_command(filled_block_image(rgb),proprio,filled_block_image(goal_rgb))
