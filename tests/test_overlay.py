import numpy as np

from segtrack.data.mot import polygons_to_rle
from segtrack.viz.overlay import draw_masks


def test_draw_masks_paints_inside_mask_leaves_rest_untouched():
    img = np.full((60, 60, 3), 200, dtype=np.uint8)
    rle = polygons_to_rle([[10, 10, 40, 10, 40, 40, 10, 40]], 60, 60)

    out = draw_masks(img, [rle], ids=[1], clss=["grape"], confs=[0.9], labels=False)

    assert out.shape == img.shape
    assert out.dtype == img.dtype
    # far corner, well outside the mask and the label chip, must be untouched
    assert (out[55:, 55:] == 200).all()
    # inside the mask the flat gray fill must have shifted toward the track color
    assert not (out[20:30, 20:30] == 200).all()


def test_draw_masks_skips_none_masks():
    img = np.full((40, 40, 3), 128, dtype=np.uint8)

    out = draw_masks(img, [None], ids=[1], clss=[0], confs=[0.5])

    assert (out == img).all()


def test_draw_masks_is_pure_does_not_mutate_input():
    img = np.full((40, 40, 3), 128, dtype=np.uint8)
    original = img.copy()
    rle = polygons_to_rle([[5, 5, 20, 5, 20, 20, 5, 20]], 40, 40)

    draw_masks(img, [rle], ids=[1], clss=[0], confs=[0.5])

    assert (img == original).all()


def test_draw_masks_same_track_id_gets_same_color_across_calls():
    img = np.full((40, 40, 3), 128, dtype=np.uint8)
    rle = polygons_to_rle([[5, 5, 20, 5, 20, 20, 5, 20]], 40, 40)

    out1 = draw_masks(img, [rle], ids=[7], clss=[0], confs=[0.5], labels=False)
    out2 = draw_masks(img, [rle], ids=[7], clss=[0], confs=[0.5], labels=False)

    assert (out1 == out2).all()
