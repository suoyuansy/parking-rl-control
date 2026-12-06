"""Goal-axis pose costs and first-hit lidar risks, independent of the learner."""
import math
import numpy as np
from .geometry import parking_errors

REWARD_TERMS = ('shaping','pose','parking_speed','boundary','near_obstacle',
                'time','direction_change','terminal')


def pose_cost(state,scene,config):
    offset,angle=parking_errors(state,scene,config)
    # In the target frame, minimize the reference sine/cosine error over both
    # valid goal headings (0 and pi). Both give the same body-center target.
    angular=1-abs(math.cos(angle))+abs(math.sin(angle))
    return math.sqrt(float(np.abs(offset).sum())+.1*angular)


def lidar_penalties(scan,config):
    kinds=np.asarray(scan.hit_types)
    boundary_mask=kinds=='boundary'
    boundary_risk=np.where(boundary_mask,.1+.9*(1-scan.distances/config.lidar_range),0.)
    # Rays start at the rectangle center. Remove the inside-body segment before
    # comparing obstacle distances with the near-car threshold.
    phi=np.arange(len(scan.distances))*2*np.pi/len(scan.distances)
    half_length=(config.front+config.rear)/2
    longitudinal=half_length/np.maximum(np.abs(np.cos(phi)),1e-12)
    lateral=(config.width/2)/np.maximum(np.abs(np.sin(phi)),1e-12)
    body_radius=np.minimum(longitudinal,lateral)
    clearance=np.maximum(scan.distances-body_radius,0.)
    near_risk=np.where(kinds=='obstacle',np.maximum(1-clearance/config.obstacle_clearance,0.)**2,0.)
    dt=config.control_dt
    return {'boundary':-config.boundary_penalty*float(np.max(boundary_risk))*dt,
            'near_obstacle':-config.obstacle_penalty*float(np.max(near_risk))*dt}


def running_penalties(state,scene,config,scan,overlap):
    vmax=config.v_max if state[3]>=0 else abs(config.v_min)
    return {'pose':-config.pose_penalty*pose_cost(state,scene,config)*config.control_dt,
            'parking_speed':-config.parking_speed_penalty*overlap*(state[3]/vmax)**2*config.control_dt,
            **lidar_penalties(scan,config)}
