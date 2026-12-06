"""Static scene geometry, layout sampling and full-body constraints."""
from dataclasses import dataclass
from functools import cached_property
import hashlib
import json
import math
import numpy as np
from shapely import affinity
from shapely.geometry import Polygon, Point, box, mapping, shape
from .config import EnvConfig


def body_center(state,config):
    offset=(config.front-config.rear)/2
    return np.asarray(state[:2],dtype=float)+offset*np.array([math.cos(state[2]),math.sin(state[2])])


def parking_errors(state,scene,config):
    """Return target-frame center offset and signed parallel-axis error."""
    target_center=np.asarray(scene.target.centroid.coords[0])
    dx,dy=body_center(state,config)-target_center
    theta=scene.goal_state[2]
    c,s=math.cos(theta),math.sin(theta)
    offset=np.array([c*dx+s*dy,-s*dx+c*dy])
    alpha=state[2]-theta
    angle=.5*math.atan2(math.sin(2*alpha),math.cos(2*alpha))
    return offset,angle


def footprint(state, config):
    x, y, theta = state[:3]
    c, s = np.cos(theta), np.sin(theta)
    local = np.array([[-config.rear,-config.width/2], [config.front,-config.width/2],
                      [config.front,config.width/2], [-config.rear,config.width/2]])
    return Polygon(local @ np.array([[c,s],[-s,c]]) + [x,y])


@dataclass(frozen=True)
class Scene:
    world: object
    obstacles: tuple
    target: object = None
    goal_state: tuple = (0.,-1.4,math.pi/2,0.,0.)

    @cached_property
    def world_with_tolerance(self):
        return self.world.buffer(1e-9, join_style='mitre')

    @cached_property
    def layout_id(self):
        payload=json.dumps(self.to_dict(),sort_keys=True,separators=(',',':'))
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    @cached_property
    def ray_segments(self):
        starts,ends,kinds=[],[],[]
        for poly,kind in [(self.world,'boundary'),*[(o,'obstacle') for o in self.obstacles]]:
            for ring in [poly.exterior,*poly.interiors]:
                coords=np.asarray(ring.coords,dtype=float)
                starts.extend(coords[:-1])
                ends.extend(coords[1:])
                kinds.extend([kind]*(len(coords)-1))
        return np.asarray(starts),np.asarray(ends),np.asarray(kinds)

    def to_dict(self):
        # JSON round trip makes tuples/lists stable across file serialization.
        return json.loads(json.dumps({'world':mapping(self.world),'obstacles':[mapping(o) for o in self.obstacles],
                                     'target':None if self.target is None else mapping(self.target),
                                     'goal_state':list(self.goal_state)}))

    @classmethod
    def from_dict(cls,data):
        scene=cls(shape(data['world']),tuple(shape(o) for o in data['obstacles']),
                  None if data['target'] is None else shape(data['target']),tuple(data['goal_state']))
        if len(scene.goal_state)!=5 or not np.all(np.isfinite(scene.goal_state)):
            raise ValueError('Invalid scene goal state')
        if any(not p.is_valid or p.is_empty or p.geom_type!='Polygon'
               for p in [scene.world,*scene.obstacles,*([scene.target] if scene.target is not None else [])]):
            raise ValueError('Scene requires valid nonempty polygons')
        return scene

    def transformed(self,angle,translation):
        def move(poly):
            if poly is None:
                return None
            return affinity.translate(affinity.rotate(poly,angle,origin=(0,0),use_radians=True),*translation)
        c,s=math.cos(angle),math.sin(angle)
        goal=np.array(self.goal_state,dtype=float)
        goal[:2]=np.array([[c,-s],[s,c]])@goal[:2]+translation
        goal[2]+=angle
        return Scene(move(self.world),tuple(move(o) for o in self.obstacles),move(self.target),tuple(goal))

    @classmethod
    def vertical(cls,config=None,rng=None):
        cfg=config or EnvConfig()
        random=rng is not None
        for _ in range(1000):
            center=np.array([cfg.goal_center_x,cfg.goal_center_y],dtype=float)
            theta=cfg.goal_heading
            if random:
                center+=rng.uniform(-cfg.layout_translation,cfg.layout_translation,2)
                theta+=rng.uniform(-cfg.layout_rotation,cfg.layout_rotation)
            forward=np.array([math.cos(theta),math.sin(theta)])
            right=np.array([math.sin(theta),-math.cos(theta)])
            offset=(cfg.front-cfg.rear)/2
            goal=np.r_[center-offset*forward,theta,0.,0.]
            local=box(-cfg.target_depth/2,-cfg.target_width/2,cfg.target_depth/2,cfg.target_width/2)
            target=affinity.translate(affinity.rotate(local,theta,origin=(0,0),use_radians=True),*center)
            obstacles=[]
            for side in (-1,1):
                neighbor_center=center+side*cfg.neighbor_spacing*right
                heading=theta
                if random:
                    lateral,longitudinal=rng.uniform(-cfg.neighbor_position_jitter,cfg.neighbor_position_jitter,2)
                    neighbor_center+=lateral*right+longitudinal*forward
                    heading+=rng.uniform(-cfg.neighbor_heading_jitter,cfg.neighbor_heading_jitter)
                neighbor_rear=neighbor_center-offset*np.array([math.cos(heading),math.sin(heading)])
                obstacles.append(footprint(np.r_[neighbor_rear,heading,0.,0.],cfg))
            half_w,half_h=cfg.scene_width/2,cfg.scene_height/2
            scene=cls(box(-half_w,-half_h,half_w,half_h),tuple(obstacles),target,tuple(goal))
            goal_body=footprint(goal,cfg)
            legal=(scene.world.covers(target) and target.covers(goal_body)
                   and all(scene.world.covers(o) and not o.intersects(target) for o in obstacles)
                   and not obstacles[0].intersects(obstacles[1]))
            if legal:
                return scene
            if not random:
                break
        raise ValueError('Cannot construct a legal layout; check scene, target and neighbor dimensions')


def assess_polygon(body,scene):
    collision=any(body.intersects(obstacle) for obstacle in scene.obstacles)
    outside=not scene.world_with_tolerance.covers(body)
    violation=max((Point(x,y).distance(scene.world) for x,y in body.exterior.coords),default=0.) if outside else 0.
    flags={'collision':bool(collision),'scene_out_of_bounds':bool(outside)}
    reason=next((key for key,value in flags.items() if value),None)
    clearance=min((body.distance(obstacle) for obstacle in scene.obstacles),default=None)
    return reason,{**flags,'world_violation_m':float(violation),
                   'obstacle_clearance_m':None if clearance is None else float(clearance)}


def assess_state(state,scene,config):
    return assess_polygon(footprint(state,config),scene)
