import math
from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np
from config import CELL_PX, GRID_COLS, GRID_ROWS

Point2D = Tuple[float, float]


def wrap_angle(a: float) -> float:
    """Wrap angle to [-pi, pi]."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def xy_to_cell(x: float, y: float) -> Tuple[int, int]:
    """Convert pixel coordinates to grid cell indices (cx, cy)."""
    cx = int(np.clip(x // CELL_PX, 0, GRID_COLS - 1))
    cy = int(np.clip(y // CELL_PX, 0, GRID_ROWS - 1))
    return cx, cy


def cell_to_xy(cx: int, cy: int) -> Point2D:
    """Return center of a grid cell in pixels."""
    return (cx + 0.5) * CELL_PX, (cy + 0.5) * CELL_PX


@dataclass
class Obstacle:
    x: float
    y: float
    r: float
    vx: float = 0.0
    vy: float = 0.0
    moving: bool = False


@dataclass
class PolygonObstacle:
    """Convex polygonal obstacle with vertices ordered counter-clockwise."""
    vertices: List[Point2D]


@dataclass
class Landmark:
    lid: int
    x: float
    y: float


@dataclass
class GoalNode:
    gid: int
    x: float
    y: float
    owner: Optional[int] = None
    reached: bool = False