import math
from dataclasses import replace
import numpy as np
import pytest
from parking_rl.config import EnvConfig
from parking_rl.env import ParkingEnv


def test_default_initial_states_cover_the_merged_ranges_without_selecting_a_stage():
    env=ParkingEnv()
    regions=set()
    try:
        for seed in range(120):
            _,info=env.reset(seed=seed)
            x,y,heading,speed,steering=info['vehicle_state']
            assert speed==0 and steering==0
            assert info['termination_reason'] is None
            assert 'stage' not in info
            if y>=8.5:
                assert 4.2<=abs(x)<=4.8 and 8.5<=y<=9.3
                if x>0:
                    assert abs(heading)<=math.radians(5)
                    regions.add('right')
                else:
                    assert abs(heading-math.pi)<=math.radians(5)
                    regions.add('left')
            else:
                near=abs(x)<=.15 and 3.5<=y<=5.5 and math.radians(85)<=heading<=math.radians(95)
                offset=abs(x)<=.5 and 4.5<=y<=7 and math.radians(75)<=heading<=math.radians(105)
                assert near or offset
                regions.add('near' if y<4.5 else 'offset')
        assert regions=={'near','offset','left','right'}
    finally:
        env.close()


def test_removed_stage_setting_is_rejected_instead_of_silently_ignored():
    with pytest.raises(TypeError):
        EnvConfig(stage='A')
    with pytest.raises(ValueError,match='stage'):
        ParkingEnv().reset(options={'stage':'A'})


def test_seed_and_mixed_observation_are_reproducible():
    a, b = ParkingEnv(), ParkingEnv()
    oa, _ = a.reset(seed=42)
    ob, _ = b.reset(seed=42)
    assert a.observation_space.contains(oa)
    assert oa['image'].shape == (1,96,144)
    assert oa['image'].dtype == np.uint8
    assert oa['state'].shape == (6,)
    for key in oa:
        np.testing.assert_array_equal(oa[key], ob[key])


def test_control_step_advances_clock_without_wall_clock_wait():
    env = ParkingEnv()
    env.reset(options={'state':[0,8,math.pi/2,0,0]})
    _, _, done, truncated, info = env.step(np.zeros(2))
    np.testing.assert_allclose(info['vehicle_state'], [0,8,math.pi/2,0,0])
    assert info['sim_time'] == pytest.approx(.1)
    assert not done and not truncated


def test_world_exit_stops_first_substep_and_does_not_clip_position():
    env = ParkingEnv()
    env.reset(options={'state':[-8.195,8,0,-1,0]})
    obs, reward, done, truncated, info = env.step(np.zeros(2))
    assert done and not truncated and reward < -50
    assert info['termination_reason'] == 'scene_out_of_bounds'
    assert info['sim_time'] == pytest.approx(.01)
    assert info['vehicle_state'][0] < -8.2
    assert info['world_violation_m'] > 0
    assert env.observation_space.contains(obs)
    with pytest.raises(RuntimeError):
        env.step(np.zeros(2))


def test_collision_stops_before_full_control_period():
    env = ParkingEnv()
    env.reset(options={'state':[2.8,5.82,math.pi/2,-1,0]})
    _, _, done, _, info = env.step(np.zeros(2))
    assert done and info['termination_reason'] == 'collision'
    assert info['sim_time'] < .1


def test_success_requires_five_consecutive_stopped_steps():
    env = ParkingEnv()
    env.reset(options={'state':[0,1.4,math.pi/2,0,0]})
    for i in range(5):
        obs, reward, done, _, info = env.step(np.zeros(2))
        assert done is (i == 4)
        assert obs['state'][-1] == pytest.approx((i+1)/5)
    assert reward > 90 and info['is_success']
    assert info['termination_reason'] == 'success'


def test_actual_deadline_is_terminal_not_sampling_truncation():
    env = ParkingEnv(replace(EnvConfig(), max_time=.2))
    env.reset(options={'state':[0,8,math.pi/2,0,0]})
    env.step(np.zeros(2))
    obs, _, done, truncated, info = env.step(np.zeros(2))
    assert done and not truncated
    assert info['termination_reason'] == 'timeout'
    assert obs['state'][-2] == 0


@pytest.mark.parametrize('state', [[0,8,0,1,0], [2.8,1.4,math.pi/2,0,0], [0,8,0,0,float('nan')]])
def test_reset_rejects_invalid_physical_state(state):
    with pytest.raises(ValueError):
        ParkingEnv().reset(options={'state':state})


def test_invalid_action_is_rejected_without_advancing_time():
    env = ParkingEnv()
    env.reset(seed=1)
    with pytest.raises(ValueError):
        env.step([float('nan'),0])
    assert env.sim_time == 0


def test_still_off_goal_cannot_get_success_from_rear_axle_only():
    env = ParkingEnv()
    env.reset(options={'state':[0,1.4,math.pi/2+.2,0,0]})
    for _ in range(5):
        _, _, done, _, info = env.step([0,0])
        assert not done and not info['is_success']
