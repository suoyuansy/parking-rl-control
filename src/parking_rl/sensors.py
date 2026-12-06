"""Exact first-hit planar range scans; independent from drawing resolution."""
from dataclasses import dataclass
import numpy as np
from shapely.geometry import Point
from .config import LIDAR_RAYS


@dataclass(frozen=True)
class LidarScan:
    origin: np.ndarray
    endpoints: np.ndarray
    distances: np.ndarray
    hit_types: tuple


def scan_lidar(state,scene,config):
    theta=float(state[2])
    origin=np.asarray(state[:2],dtype=float)+(config.front-config.rear)/2*np.array([np.cos(theta),np.sin(theta)])
    angles=theta+np.arange(LIDAR_RAYS)*2*np.pi/LIDAR_RAYS
    directions=np.column_stack([np.cos(angles),np.sin(angles)])
    start,end,kinds=scene.ray_segments
    segment=end-start
    displacement=start-origin
    def cross(a,b):
        return a[...,0]*b[...,1]-a[...,1]*b[...,0]
    denom=cross(directions[:,None,:],segment[None,:,:])
    nonparallel=np.abs(denom)>1e-12
    t=np.full_like(denom,np.inf)
    u=np.full_like(denom,np.inf)
    np.divide(cross(displacement,segment)[None,:],denom,out=t,where=nonparallel)
    np.divide(cross(displacement[None,:,:],directions[:,None,:]),denom,out=u,where=nonparallel)
    valid=nonparallel&(t>=-1e-9)&(u>=-1e-9)&(u<=1+1e-9)
    candidates=np.where(valid,np.maximum(t,0),np.inf)
    # Collinear edges also intersect rays: take the nearest forward endpoint.
    projections=directions@displacement.T
    projections_end=directions@(end-origin).T
    collinear=(~nonparallel)&(np.abs(cross(displacement[None,:,:],directions[:,None,:]))<1e-9)
    near=np.maximum(np.minimum(projections,projections_end),0.)
    candidates=np.where(collinear&(np.maximum(projections,projections_end)>=0),near,candidates)
    indices=np.argmin(candidates,axis=1)
    nearest=candidates[np.arange(LIDAR_RAYS),indices]
    hit=nearest<=config.lidar_range+1e-9
    distances=np.minimum(nearest,config.lidar_range)
    labels=np.where(hit,kinds[indices],'none')
    # A sensor origin inside an obstacle/outside the world reports zero clearance.
    point=Point(*origin)
    if not scene.world_with_tolerance.covers(point):
        distances[:]=0.
        labels[:]='boundary'
    elif any(o.covers(point) for o in scene.obstacles):
        distances[:]=0.
        labels[:]='obstacle'
    return LidarScan(origin,origin+distances[:,None]*directions,distances,tuple(labels.tolist()))
