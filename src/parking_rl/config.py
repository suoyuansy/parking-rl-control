"""Shared environment configuration."""
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

TASK_ID = 'centered-lidar8-parking-v9'
LIDAR_RAYS = 8
OBSERVATION_SCHEMA = 'relative-center-axis-8+lidar-8+last-motion-direction'
DEFAULT_TRAINING_STEPS = 2_000_000
# Source-level reset parameters; copied into manifests separately from EnvConfig.
START_SAMPLING = {
    'name':'restricted-near-side-v1','near_probability':.6,
    'near_lateral':.25,'near_distance':[1.,3.5],'near_heading_max':math.pi/18,
    'side_lateral':[3.8,5.2],'side_distance':[3.8,4.8],'side_heading_max':math.pi/12,
}


@dataclass(frozen=True)
class EnvConfig:
    wheelbase: float = 2.6
    front: float = 3.6
    rear: float = .8
    width: float = 1.8
    control_dt: float = .1
    max_episode_steps: int = 10000
    time_observation_scale: float = 30.
    time_penalty_initial: float = .1
    time_penalty_growth: float = .01
    time_penalty_max: float = 1.
    direction_change_penalty: float = 20.
    direction_deadband: float = .02
    shaping_weight: float = 10.
    pose_penalty: float = 1.
    parking_speed_penalty: float = 4.
    boundary_penalty: float = 2.
    obstacle_penalty: float = 2.
    obstacle_clearance: float = .4
    v_min: float = -1.2
    v_max: float = 1.2
    steering_max: float = .6
    acceleration_max: float = 1.
    omega_max: float = .5
    goal_center_x: float = 0.
    goal_center_y: float = 0.
    goal_heading: float = math.pi / 2
    scene_width: float = 20.
    scene_height: float = 15.
    target_width: float = 2.8
    target_depth: float = 5.8
    neighbor_spacing: float = 2.8
    randomize_layout: bool = False
    layout_translation: float = .6
    layout_rotation: float = math.pi / 6
    neighbor_position_jitter: float = .15
    neighbor_heading_jitter: float = math.pi / 60
    lidar_range: float = 5.
    position_scale: float = 25.
    position_tolerance: float = .3
    heading_tolerance: float = math.pi / 18
    speed_tolerance: float = .05
    hold_steps: int = 2
    gamma: float = .995

    def __post_init__(self):
        for key in ('hold_steps','max_episode_steps'):
            if not isinstance(getattr(self,key),int) or isinstance(getattr(self,key),bool):
                raise ValueError(f'{key} must be an integer')
        if not isinstance(self.randomize_layout,bool):
            raise ValueError('randomize_layout must be a boolean')
        if not all(math.isfinite(getattr(self,key)) for key in ('goal_center_x','goal_center_y','goal_heading')):
            raise ValueError('Goal coordinates and heading must be finite')
        positive = ('wheelbase','front','rear','width','control_dt',
                    'time_observation_scale','time_penalty_max',
                    'steering_max','acceleration_max','omega_max',
                    'position_tolerance','heading_tolerance','speed_tolerance',
                    'obstacle_clearance','scene_width','scene_height','target_width','target_depth',
                    'neighbor_spacing','lidar_range','position_scale')
        if any(not math.isfinite(getattr(self, k)) or getattr(self, k) <= 0 for k in positive):
            raise ValueError('Geometric, timing and bound parameters must be finite and positive')
        if any(not math.isfinite(getattr(self,key)) or getattr(self,key)<0
               for key in ('time_penalty_initial','time_penalty_growth','layout_translation',
                           'layout_rotation','neighbor_position_jitter','neighbor_heading_jitter',
                           'direction_change_penalty','direction_deadband','shaping_weight',
                           'pose_penalty','parking_speed_penalty','boundary_penalty','obstacle_penalty')):
            raise ValueError('Cost, randomization and direction parameters must be finite and nonnegative')
        if self.time_penalty_max<self.time_penalty_initial:
            raise ValueError('Time penalty maximum must be at least its initial rate')
        if (not all(math.isfinite(value) for value in (self.v_min,self.v_max,self.gamma))
                or not self.v_min < 0 < self.v_max or not 0 < self.gamma < 1):
            raise ValueError('Require finite v_min < 0 < v_max and 0 < gamma < 1')
        if self.direction_deadband>=min(abs(self.v_min),self.v_max):
            raise ValueError('direction_deadband must be smaller than both speed limits')
        if self.steering_max >= math.pi / 2:
            raise ValueError('Invalid steering bound')
        if self.hold_steps < 1 or self.max_episode_steps < 1:
            raise ValueError('Invalid holding interval or episode step limit')
        if self.position_scale < math.hypot(self.scene_width,self.scene_height):
            raise ValueError('position_scale must cover the scene diagonal')
        if self.target_width < self.width or self.target_depth < self.front+self.rear:
            raise ValueError('Target must fit the vehicle')

    def to_dict(self):
        return asdict(self)

def load_config(path=None):
    if path is None:
        return EnvConfig()
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if 'steering_tolerance' in data:
        raise ValueError('steering_tolerance has been removed; parking success uses body-center position, parallel heading and low speed')
    if 'stage' in data:
        raise ValueError('The stage field has been removed; use the current merged-task configuration')
    if 'max_time' in data:
        raise ValueError('The max_time field has been removed; use max_episode_steps')
    if 'integration_dt' in data:
        raise ValueError('The integration_dt field has been removed; use the unified control_dt time step')
    if set(data)&{'goal_x','goal_y','image_width','image_height'}:
        raise ValueError('Legacy image-task configuration; use goal_center_x/goal_center_y and numerical observations')
    return EnvConfig(**data)
