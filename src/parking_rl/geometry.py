"""World geometry and full-body constraints."""
from dataclasses import dataclass
from functools import cached_property
import numpy as np
from shapely.geometry import Polygon, box
from .config import EnvConfig


@dataclass(frozen=True)
class Scene:
    world: object
    drivable: object
    obstacles: tuple
    target: object = None

    @cached_property
    def road_with_tolerance(self):
        return self.drivable.buffer(1e-9, join_style='mitre')

    @classmethod
    def vertical(cls, config=None):
        cfg = config or EnvConfig()
        obstacles = tuple(footprint(np.array([x,1.4,np.pi/2,0,0]), cfg) for x in (-2.8,2.8))
        return cls(box(-9,0,9,12), box(-9,5.8,9,12).union(box(-4.2,0,4.2,5.8)),
                   obstacles, box(-1.4,0,1.4,5.8))


def footprint(state, config):
    x, y, theta = state[:3]
    c, s = np.cos(theta), np.sin(theta)
    local = np.array([[-config.rear,-config.width/2], [config.front,-config.width/2],
                      [config.front,config.width/2], [-config.rear,config.width/2]])
    return Polygon(local @ np.array([[c,s],[-s,c]]) + [x,y])


def assess_polygon(body, scene):
    collision = any(body.intersects(obstacle) for obstacle in scene.obstacles)
    wx0, wy0, wx1, wy1 = scene.world.bounds
    bx0, by0, bx1, by1 = body.bounds
    world_violation = max(wx0-bx0, wy0-by0, bx1-wx1, by1-wy1, 0.)
    outside_world = world_violation > 1e-9
    outside_road = not scene.road_with_tolerance.covers(body)
    flags = {'collision': bool(collision), 'scene_out_of_bounds': bool(outside_world),
             'road_out_of_bounds': bool(outside_road)}
    reason = next((key for key, value in flags.items() if value), None)
    clearance = min((body.distance(obstacle) for obstacle in scene.obstacles), default=None)
    return reason, {**flags, 'world_violation_m': float(world_violation),
                    'obstacle_clearance_m': None if clearance is None else float(clearance)}


def assess_state(state, scene, config):
    return assess_polygon(footprint(state, config), scene)
