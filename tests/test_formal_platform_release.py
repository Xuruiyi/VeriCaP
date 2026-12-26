"""Independent synthetic RGB-D geometry and adversarial endpoint controls, without a scene reset."""

from copy import deepcopy
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
from vericap_formal_marker import marker, release_evidence

CAMERAS = (289.0, 433.0)
SIZES = (18, 24)
LEVELS = (0.003, 0.006)
DIRECTIONS = (0, 1, 2, 3)
POSITIVE = ("clear", "quarter", "half", "dark_side", "mixed_depth")
NEGATIVE = (
    "table_hole",
    "wrong_depth",
    "missing",
    "wrong_source",
    "pseudo_red",
    "nonred",
    "move",
    "ghost",
    "new_edge",
    "old_edge",
    "outline",
    "two_rows",
    "second_red",
    "false_depth_mix",
    "excess_mix",
    "hue_error",
    "subpixel",
    "fake_clear",
    "edge_pinhole",
)


def synthetic(focal, half, z, rotation, mode):
    n, y, x = 154, 76, 110
    rgb = np.full((n, n, 3), 110, dtype=np.uint8)
    depth = np.full((n, n), 0.75)
    pad = np.s_[y - half : y + half, x - half : x + half]
    blue, red, shade = (
        np.array([59.0, 119.0, 226.0]),
        np.array([241.0, 48.0, 48.0]),
        np.array([35.0, 4.0, 4.0]),
    )
    rgb[pad] = blue
    depth[pad] -= z
    camera = np.array([[focal, 0.0, n / 2], [0.0, focal, n / 2], [0.0, 0.0, 1.0]])
    pose = np.diag([1.0, -1.0, -1.0, 1.0])
    pose[2, 3] = 0.75
    first = SimpleNamespace(rgb=rgb.copy(), depth=depth.copy(), K=camera, T=pose)
    source = np.s_[y - 9 : y + 9, 25:43]
    first.rgb[source] = red
    first.depth[source] = 0.704
    inside = (y, x - half + 3)
    edge = (y, x - 10)
    if mode in ("move", "ghost"):
        rgb[:] = 110
        depth[:] = 0.75
        shifted = np.s_[y - half : y + half, x - half + 3 : x + half + 3]
        rgb[shifted] = blue
        depth[shifted] -= z
        if mode == "ghost":
            rgb[pad] = blue
            depth[pad] = 0.75 - z
    block = np.s_[y - 9 : y + 9, x - 9 : x + 9]
    rgb[block] = red
    depth[block] = 0.704
    if mode in ("dark_side", "mixed_depth"):
        rgb[y - 9 : y + 9, x - 10] = shade
        depth[y - 9 : y + 9, x - 10] = 0.725
        rgb[y, x - 11] = np.round(blue * 0.25 + shade * 0.75)
        if mode == "mixed_depth":
            depth[y, x - 11] = 0.735
    elif mode in (
        "quarter",
        "half",
        "wrong_source",
        "false_depth_mix",
        "excess_mix",
        "hue_error",
        "two_rows",
    ):
        alpha = {"half": 0.5, "excess_mix": 0.75}.get(mode, 0.25)
        foreground = np.array([60.0, 210.0, 30.0]) if mode == "wrong_source" else red
        rgb[edge] = np.round(blue * (1 - alpha) + foreground * alpha)
        if mode == "false_depth_mix":
            depth[edge] -= 0.008
        if mode == "hue_error":
            rgb[edge][1] += 12
        if mode == "two_rows":
            rgb[y, x - 11] = rgb[edge]
    elif mode == "table_hole":
        depth[inside] = 0.75
        rgb[inside] = 110
    elif mode == "wrong_depth":
        depth[inside] -= 0.003
    elif mode == "missing":
        depth[inside] = 0.0
    elif mode == "pseudo_red":
        rgb[edge] = red
    elif mode == "nonred":
        depth[inside] = 0.704
        rgb[inside] = [80, 140, 80]
    elif mode == "new_edge":
        rgb[y, x - half - 1] = blue
        depth[y, x - half - 1] = 0.75 - z
    elif mode == "old_edge":
        rgb[y, x - half] = 110
        depth[y, x - half] = 0.75
    elif mode == "outline":
        rgb[y + 10 : y + half - 1, x - half + 1 : x + half - 1] = 110
    elif mode == "second_red":
        rgb[inside] = red
        depth[inside] = 0.704
    elif mode == "subpixel":
        rgb[y - half : y + half, x - half] = np.round(0.75 * blue + 0.25 * 110)
    elif mode == "fake_clear":
        rgb[block] = blue
        depth[block] = 0.75 - z
    elif mode == "edge_pinhole":
        rgb[edge] = 110
        depth[edge] = 0.75
    last = SimpleNamespace(rgb=rgb, depth=depth, K=camera, T=pose)
    for view in (first, last):
        view.rgb = np.rot90(view.rgb, rotation).copy()
        view.depth = np.rot90(view.depth, rotation).copy()
    return first, last


@pytest.mark.parametrize("args", tuple(product(CAMERAS, SIZES, LEVELS, DIRECTIONS)))
def test_public_coverage(args):
    for mode in POSITIVE + NEGATIVE:
        first, last = synthetic(*args, mode)
        result = release_evidence(last, marker(first))
        assert result["confirmed"] == (mode in POSITIVE), (args, mode, result)


def test_camera_mismatch():
    first, last = synthetic(CAMERAS[0], SIZES[0], LEVELS[0], 0, "clear")
    last.T = deepcopy(last.T)
    last.T[2, 3] += 0.001
    assert not release_evidence(last, marker(first))["confirmed"]
