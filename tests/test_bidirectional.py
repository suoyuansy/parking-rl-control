"""Physical bidirectional control, larger steps, and overshoot recovery."""
from dataclasses import replace
import math
import numpy as np
import pytest
from parking_rl.config import EnvConfig
from parking_rl.env import ParkingEnv
from parking_rl.dynamics import physical_action,integrate


@pytest.mark.parametrize('sign',[-1,1])
def test_rest_can_move_in_either_direction_with_one_default_step(sign):
    env=ParkingEnv()
    env.reset(options={'state':[0,-1.6,math.pi/2,0,0]})
    _,_,terminated,truncated,info=env.step([sign,0])
    assert not terminated and not truncated
    assert info['sim_time']==pytest.approx(.1)
    np.testing.assert_allclose(info['vehicle_state'],[0,-1.6+sign*.005,math.pi/2,sign*.1,0],atol=1e-12)


def test_reverse_braking_crosses_zero_continuously_then_moves_forward():
    cfg=EnvConfig()
    state=np.array([0,-1.6,math.pi/2,-.1,0])
    stopped=integrate(state,physical_action(state,[1,0],cfg),cfg.control_dt,cfg.wheelbase)
    assert stopped[3]==pytest.approx(0.,abs=1e-12)
    forward=integrate(stopped,physical_action(stopped,[1,0],cfg),cfg.control_dt,cfg.wheelbase)
    assert forward[3]==pytest.approx(.1)
    assert forward[1]>stopped[1]


def test_a_car_past_the_goal_can_correct_forward_and_finish():
    env=ParkingEnv()
    env.reset(options={'state':[0,-6.2,math.pi/2,0,0]})
    for _ in range(4):
        env.step([1,0])
    for _ in range(4):
        env.step([-1,0])
    assert env.vehicle_state[1]>-6.2
    assert abs(env.vehicle_state[3])<1e-12
    for _ in range(4):
        _,_,terminated,truncated,info=env.step([0,0])
    assert terminated and not truncated and info['is_success']
    assert info['position_error_m']<=env.config.position_tolerance


@pytest.mark.parametrize('speed,expected',[(.8,.5),(-.4,-.5)])
def test_speed_observation_uses_the_corresponding_direction_limit(speed,expected):
    env=ParkingEnv(replace(EnvConfig(),v_min=-.8,v_max=1.6))
    obs,_=env.reset(options={'state':[0,-1.6,math.pi/2,speed,0]})
    assert env.observation_space.contains(obs)
    assert obs[4]==pytest.approx(expected)


@pytest.mark.parametrize('speed',[-1.2,1.2])
def test_acceleration_mapping_respects_both_speed_limits(speed):
    cfg=EnvConfig()
    state=np.array([0,-1.6,0,speed,0])
    for q in np.linspace(-1,1,11):
        control=physical_action(state,[q,0],cfg)
        updated=integrate(state,control,cfg.control_dt,cfg.wheelbase)
        assert cfg.v_min-1e-12<=updated[3]<=cfg.v_max+1e-12


@pytest.mark.parametrize('changes',[{'v_min':0.},{'v_max':0.},{'v_max':float('inf')},{'v_min':float('-inf')}])
def test_bidirectional_bounds_must_be_finite_and_straddle_zero(changes):
    with pytest.raises(ValueError):
        replace(EnvConfig(),**changes)
