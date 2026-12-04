"""Shared environment configuration."""
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

TASK_ID = 'vertical-unlimited-v2'


@dataclass(frozen=True)
class EnvConfig:
    wheelbase: float = 2.6
    front: float = 3.6
    rear: float = .8
    width: float = 1.8
    control_dt: float = .1
    integration_dt: float = .01
    time_observation_scale: float = 30.
    time_penalty_initial: float = .1
    time_penalty_growth: float = .01
    time_penalty_max: float = 1.
    v_min: float = -1.2
    v_max: float = 0.
    steering_max: float = .6
    acceleration_max: float = 1.
    omega_max: float = .5
    goal_x: float = 0.
    goal_y: float = 1.4
    goal_heading: float = math.pi / 2
    position_tolerance: float = .15
    heading_tolerance: float = math.pi / 60
    speed_tolerance: float = .05
    steering_tolerance: float = .05
    hold_steps: int = 5
    image_width: int = 144
    image_height: int = 96
    gamma: float = .995

    def __post_init__(self):
        for key in ('hold_steps','image_width','image_height'):
            if not isinstance(getattr(self,key),int) or isinstance(getattr(self,key),bool):
                raise ValueError(f'{key} must be an integer')
        if not all(math.isfinite(getattr(self,key)) for key in ('goal_x','goal_y','goal_heading')):
            raise ValueError('Goal coordinates and heading must be finite')
        positive = ('wheelbase','front','rear','width','control_dt','integration_dt',
                    'time_observation_scale','time_penalty_max',
                    'steering_max','acceleration_max','omega_max',
                    'position_tolerance','heading_tolerance','speed_tolerance',
                    'steering_tolerance')
        if any(not math.isfinite(getattr(self, k)) or getattr(self, k) <= 0 for k in positive):
            raise ValueError('Geometric, timing and bound parameters must be finite and positive')
        if any(not math.isfinite(getattr(self,key)) or getattr(self,key)<0
               for key in ('time_penalty_initial','time_penalty_growth')):
            raise ValueError('Time penalty initial rate and growth must be finite and nonnegative')
        if self.time_penalty_max<self.time_penalty_initial:
            raise ValueError('Time penalty maximum must be at least its initial rate')
        if not self.v_min < self.v_max == 0 or not 0 < self.gamma < 1:
            raise ValueError('Require v_min < v_max == 0 (stationary reset) and 0 < gamma < 1')
        if self.steering_max >= math.pi / 2:
            raise ValueError('Invalid steering bound')
        ratio = self.control_dt / self.integration_dt
        if not math.isclose(ratio, round(ratio), abs_tol=1e-8):
            raise ValueError('Control interval must contain whole integration steps')
        if self.hold_steps < 1 or min(self.image_width,self.image_height) < 36:
            raise ValueError('Invalid holding interval or CNN image size')

    def to_dict(self):
        return asdict(self)

def load_config(path=None):
    if path is None:
        return EnvConfig()
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if 'stage' in data:
        raise ValueError('The stage field has been removed; use the current merged-task configuration')
    if 'max_time' in data:
        raise ValueError('The max_time field has been removed; episodes have no time limit')
    return EnvConfig(**data)
