import math
from dataclasses import replace
import numpy as np
import pytest
import parking_rl.env as environment_module
from parking_rl.config import EnvConfig, load_config
from parking_rl.env import ParkingEnv
from parking_rl.geometry import footprint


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
    _, _, done, truncated, info = env.step([1,0])
    np.testing.assert_allclose(info['vehicle_state'], [0,8,math.pi/2,0,0])
    assert info['sim_time'] == pytest.approx(.1)
    assert not done and not truncated


def test_world_exit_is_terminal_at_fixed_step_end_without_clipping_position():
    env = ParkingEnv()
    env.reset(options={'state':[-8.195,8,0,-1,0]})
    obs, reward, done, truncated, info = env.step(np.zeros(2))
    assert done and not truncated and reward < -50
    assert info['termination_reason'] == 'scene_out_of_bounds'
    assert info['sim_time'] == pytest.approx(.1)
    assert info['vehicle_state'][0] < -8.2
    assert info['world_violation_m'] > 0
    assert env.observation_space.contains(obs)
    with pytest.raises(RuntimeError):
        env.step(np.zeros(2))


def test_collision_is_terminal_at_fixed_step_end():
    env = ParkingEnv()
    env.reset(options={'state':[2.8,5.82,math.pi/2,-1,0]})
    _, _, done, _, info = env.step(np.zeros(2))
    assert done and info['termination_reason'] == 'collision'
    assert info['sim_time'] == pytest.approx(.1)


def test_success_requires_five_consecutive_stopped_steps():
    env = ParkingEnv()
    env.reset(options={'state':[0,1.4,math.pi/2,0,0]})
    for i in range(5):
        obs, reward, done, _, info = env.step([1,0])
        assert done is (i == 4)
        assert obs['state'][-1] == pytest.approx((i+1)/5)
    assert reward > 90 and info['is_success']
    assert info['termination_reason'] == 'success'


def test_relaxed_default_angles_allow_a_covered_car_to_finish_after_five_steps():
    env=ParkingEnv()
    try:
        env.reset(options={'state':[0,1.4,math.pi/2+math.radians(6),0,.1]})
        assert env.scene.target.covers(footprint(env.vehicle_state,env.config))
        for i in range(5):
            obs,_,done,truncated,info=env.step([1,0])
            assert not truncated and done is (i==4)
            assert obs['state'][-1]==pytest.approx((i+1)/5)
        assert info['termination_reason']=='success'
    finally:
        env.close()


@pytest.mark.parametrize('x,heading_error_deg,steering',[(.145,10.5,0.),(0.,0.,.16)])
def test_relaxed_angles_still_reject_errors_above_the_new_thresholds(x,heading_error_deg,steering):
    env=ParkingEnv()
    try:
        env.reset(options={'state':[x,1.4,math.pi/2+math.radians(heading_error_deg),0,steering]})
        assert env.scene.target.covers(footprint(env.vehicle_state,env.config))
        for _ in range(5):
            obs,_,done,_,info=env.step([1,0])
            assert not done and not info['is_success'] and obs['state'][-1]==0
    finally:
        env.close()


def test_goal_uses_the_parking_region_instead_of_the_ideal_car_outline():
    env=ParkingEnv()
    try:
        env.reset(options={'state':[0,1.5,math.pi/2,0,0]})
        body=footprint(env.vehicle_state,env.config)
        ideal=footprint([0,1.4,math.pi/2,0,0],env.config)
        assert not ideal.covers(body) and env.scene.target.covers(body)
        for _ in range(5):
            _,_,_,_,info=env.step([1,0])
        assert info['is_success']
    finally:
        env.close()


def test_relaxed_heading_does_not_allow_a_car_corner_outside_the_parking_region():
    env=ParkingEnv()
    try:
        env.reset(options={'state':[0,1.4,math.pi/2+math.radians(9),0,0]})
        assert not env.scene.target.covers(footprint(env.vehicle_state,env.config))
        for _ in range(5):
            obs,_,done,_,info=env.step([1,0])
            assert not done and not info['is_success'] and obs['state'][-1]==0
    finally:
        env.close()


def test_episode_continues_past_thirty_seconds_without_termination_or_truncation():
    env = ParkingEnv()
    env.reset(options={'state':[0,8,math.pi/2,0,0]})
    for _ in range(350):
        obs, _, done, truncated, info = env.step([1,0])
        assert not done and not truncated
        assert info['termination_reason'] is None
    assert info['sim_time'] == pytest.approx(35.)
    assert env.observation_space.contains(obs)


def test_clock_is_derived_from_unified_control_step_count():
    env = ParkingEnv()
    env.reset(options={'state':[0,8,math.pi/2,0,0]})
    for _ in range(3):
        env.step([0,0])
    assert env.control_steps == 3
    assert env.sim_time == env.control_steps*env.config.control_dt
    assert not hasattr(env.config,'integration_dt')
    env.reset(options={'state':[-8.195,8,0,-1,0]})
    _, _, done, _, info = env.step([0,0])
    assert done and env.control_steps == 1
    assert info['sim_time'] == .1


def test_each_action_performs_one_rk4_update_and_one_geometry_check(monkeypatch):
    env=ParkingEnv()
    env.reset(options={'state':[0,8,math.pi/2,-.5,.1]})
    original_integrate=environment_module.integrate
    original_assess=environment_module.assess_state
    updates=[]
    checks=[]
    def integrate_once(state,control,dt,wheelbase):
        updates.append(dt)
        return original_integrate(state,control,dt,wheelbase)
    def assess_once(state,scene,config):
        checks.append(state.copy())
        return original_assess(state,scene,config)
    monkeypatch.setattr(environment_module,'integrate',integrate_once)
    monkeypatch.setattr(environment_module,'assess_state',assess_once)
    env.step([0,0])
    assert updates==[.1]
    assert len(checks)==1


def test_removed_substep_configuration_is_rejected(tmp_path):
    path=tmp_path/'substeps.json'
    path.write_text('{"integration_dt":0.01}',encoding='utf-8')
    with pytest.raises(ValueError,match='integration_dt'):
        load_config(path)


def test_elapsed_time_observation_starts_at_zero_and_increases():
    env = ParkingEnv()
    obs, _ = env.reset(options={'state':[0,8,math.pi/2,0,0]})
    assert obs['state'][-2] == 0
    obs, _, _, _, _ = env.step([0,0])
    assert obs['state'][-2] == pytest.approx(.1/(30+.1))


def test_time_penalty_grows_as_the_episode_continues():
    env = ParkingEnv()
    env.reset(options={'state':[0,8,math.pi/2,0,0]})
    _, _, _, _, first = env.step([0,0])
    _, _, _, _, second = env.step([0,0])
    assert first['reward_terms']['time'] == pytest.approx(-.01005)
    assert second['reward_terms']['time'] == pytest.approx(-.01015)


@pytest.mark.parametrize('growth,expected_cost',[(0.,.02),(2.,.044375)])
def test_integrated_time_penalty_handles_rate_cap_and_control_step_partition(growth,expected_cost):
    config = replace(EnvConfig(),time_penalty_initial=.1,time_penalty_growth=growth,time_penalty_max=.25)
    costs=[]
    for dt in (.1,.2):
        env=ParkingEnv(replace(config,control_dt=dt))
        env.reset(options={'state':[0,8,math.pi/2,0,0]})
        cost=0.
        for _ in range(round(.2/dt)):
            _, _, _, _, info=env.step([0,0])
            cost-=info['reward_terms']['time']
        costs.append(cost)
    np.testing.assert_allclose(costs,[expected_cost,expected_cost],atol=1e-12)


@pytest.mark.parametrize('changes',[
    {'time_observation_scale':0.}, {'time_penalty_initial':-.1},
    {'time_penalty_growth':-.01}, {'time_penalty_max':.05},
    {'time_penalty_growth':float('nan')},
])
def test_time_parameters_reject_invalid_values(changes):
    with pytest.raises(ValueError):
        replace(EnvConfig(),**changes)


def test_old_deadline_configuration_is_rejected_explicitly(tmp_path):
    path=tmp_path/'old.json'
    path.write_text('{"max_time":30}',encoding='utf-8')
    with pytest.raises(ValueError,match='max_time'):
        load_config(path)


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
        _, _, done, _, info = env.step([1,0])
        assert not done and not info['is_success']
