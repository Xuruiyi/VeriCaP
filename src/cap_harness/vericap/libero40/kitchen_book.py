"""Seat an upright book inside the measured rear bay of a desk caddy."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .kitchen_common import above, execute, goto, let_go, pinch
from .kitchen_vision import Unresolved, bounds, components, midpoint, require
from .motion import down


@dataclass(frozen=True)
class Bookcase:
    book: np.ndarray
    jaw: float
    bay: np.ndarray
    rim: float
    divider: float
    clearance: float


def caddy(scene):
    # Upright book: estimate the grasp across the measured short axis.
    band = scene.room & (scene.h > 0.122) & (scene.h < 0.15)
    for region in components(band, 80):
        pts = scene.xyz[region]
        top = np.quantile(pts[:, 2], 0.98)
        edge = pts[pts[:, 2] > top - 0.008]
        if len(edge) < 50:
            continue
        _, axes = np.linalg.eigh(np.cov(edge[:, :2].T))
        span = np.ptp(edge[:, :2] @ axes, axis=0)
        if 0.015 < span[0] < 0.047 and 0.084 < span[1] < 0.136:
            break
    else:
        raise Unresolved("book edge")
    short = axes[:, 0]
    jaw = np.arctan2(short[1], short[0]) % np.pi
    book = midpoint(edge)
    book[2] = top
    rear = scene.xyz[
        scene.room
        & (scene.h > 0.16)
        & (scene.h < 0.19)
        & (scene.red < 94)
        & (scene.x < book[0] - 0.085)
    ]
    low, high = bounds(require(rear, 120, "caddy rim"), 0.003)
    if high[1] - low[1] < 0.31:
        raise Unresolved("caddy width")
    # Back bay spans half the depth of the central third.
    bay = (low + high) / 2
    bay[0] = low[0] + (high[0] - low[0]) * 0.25
    bay[2] = scene.table
    # Fit the interior faces locally. Outer rims have different heights
    # and perspective biases, especially along the back panel.
    dx, dy = scene.x - bay[0], scene.y - bay[1]
    middle = (abs(dx) < 0.051) & (abs(dy) < 0.039) & (scene.h > 0.055) & (scene.h < 0.188)
    side = (abs(dx) < 0.025) & (abs(dy) < 0.105) & (scene.h > 0.085) & (scene.h < 0.188)
    back = require(scene.x[middle & (dx < 0)], 45, "rear wall")
    front = require(scene.xyz[middle & (dx > 0)], 45, "divider")
    left = require(scene.y[side & (dy < 0)], 22, "left wall")
    right = require(scene.y[side & (dy > 0)], 22, "right wall")
    bay[0] = (np.quantile(back, 0.99) + np.quantile(front[:, 0], 0.01)) / 2
    first, last = np.quantile(left, 0.99), np.quantile(right, 0.01)
    bay[1] = (first + last) / 2
    divider = np.quantile(front[:, 2], 0.994)
    clearance = float(last - first - span[1])
    if not 0.003 < clearance < 0.039:
        raise Unresolved("narrow bay")
    return Bookcase(book, float(jaw), bay, float(high[2]), float(divider), clearance)


def book(bot, scene, _index):
    rack = caddy(scene)
    p = rack.book - [0.0, 0.0, 0.029]
    lift = p[2] - scene.table
    height = rack.rim + lift + 0.061
    # Set the book diagonally into the slot, one lower corner entering
    # first and the opposite edge braced against the centre divider.
    source = down(rack.jaw)
    upright = down(np.deg2rad(22.0))
    release = above(rack.bay, rack.divider + lift + 0.007)
    release[:2] += [0.011, -0.003]
    bot.event("book_bay", bay=rack.bay, divider=rack.divider, gap=rack.clearance)
    pinch(bot, p, source)
    goto(bot, above(p, height), source, 0.005)
    goto(bot, above(release, height), upright, 0.006)
    goto(bot, release, upright, 0.003, contact=0.008)
    let_go(bot, above(release, height), upright)


def run(bot, index):
    if index != 9:
        raise ValueError("unexpected task")
    execute(bot, index, book)
