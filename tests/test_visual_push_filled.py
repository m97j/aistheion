import inspect
import numpy as np
import pytest
from aistheion.control.visual_push import block_pixels,visual_push_command
from aistheion.control.visual_push_filled import filled_block_image,visual_push_filled_command


def test_both_native_fill_and_border_count():
    image=np.full((3,96,96),255,dtype=np.uint8)
    image[:,10:30,20:40]=np.array([119,136,153])[:,None,None]
    image[:,12:28,22:38]=np.array([142,163,183])[:,None,None]
    original=image.copy()
    assert len(block_pixels(image))==144
    located=block_pixels(filled_block_image(image))
    assert len(located)==400 and np.allclose(located.mean(0),[30*512/96,20*512/96])
    assert np.array_equal(image,original)


def test_unrelated_colors_are_not_block():
    image=np.zeros((3,96,96),dtype=np.uint8)
    image[:,10:20,10:20]=np.array([65,105,225])[:,None,None]
    image[:,30:50,30:50]=np.array([144,238,144])[:,None,None]
    assert block_pixels(filled_block_image(image)) is None
    action,report=visual_push_filled_command(image,np.array([100,100,0,0]),image)
    assert np.array_equal(action,[0,0]) and report["status"]=="missing_visual_block"


def test_nominal_solid_color_preserves_original_control():
    image=np.full((3,96,96),255,dtype=np.uint8);goal=image.copy()
    image[:,30:45,30:45]=np.array([119,136,153])[:,None,None]
    goal[:,40:55,30:45]=np.array([119,136,153])[:,None,None]
    prop=np.array([200.,120.,0,0])
    assert np.array_equal(visual_push_filled_command(image,prop,goal)[0],
                          visual_push_command(image,prop,goal)[0])


def test_fill_reference_accepts_only_permitted_inputs():
    assert list(inspect.signature(visual_push_filled_command).parameters)==["rgb","proprio","goal_rgb"]
    with pytest.raises(ValueError):filled_block_image(np.zeros((96,96,3),dtype=np.uint8))
