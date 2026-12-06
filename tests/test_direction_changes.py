"""Penalize actual reversals, including those separated by a stationary interval."""
from dataclasses import replace
import math
import numpy as np
import pytest
from parking_rl.config import EnvConfig
from parking_rl.env import ParkingEnv
from parking_rl.rewards import REWARD_TERMS


def make_env(speed=0.,y=3.0,config=None):
    env=ParkingEnv(config)
    env.reset(options={'state':[0,y,math.pi/2,speed,0]})
    return env


def test_direct_direction_changes_are_charged_once_each():
    env=make_env(.03)
    obs,_,_,_,info=env.step([-1,0])
    assert info['direction_changed'] and info['direction_change_count']==1
    assert info['reward_terms']['direction_change']==-20.
    assert obs[-1]==-1 and info['last_motion_direction']==-1
    _,_,_,_,same=env.step([0,0])
    assert not same['direction_changed'] and same['reward_terms']['direction_change']==0.
    _,_,_,_,back=env.step([1,0])
    assert back['direction_changed'] and back['direction_change_count']==2


def test_stopping_does_not_erase_the_direction_before_reverse_start():
    env=make_env(.1)
    obs,_,_,_,info=env.step([-1,0])
    assert abs(env.vehicle_state[3])<1e-12
    assert obs[-1]==1 and not info['direction_changed']
    for _ in range(5):
        obs,_,_,_,info=env.step([0,0])
        assert obs[-1]==1 and info['direction_change_count']==0
    _,_,_,_,info=env.step([-1,0])
    assert info['direction_change_count']==1
    assert info['reward_terms']['direction_change']==-env.config.direction_change_penalty


@pytest.mark.parametrize('sign',[-1,1])
def test_first_start_is_free_and_reset_clears_direction_memory(sign):
    env=make_env()
    _,_,_,_,info=env.step([sign,0])
    assert not info['direction_changed'] and info['direction_change_count']==0
    obs,_=env.reset(options={'state':[0,3.0,math.pi/2,0,0]})
    assert obs.shape==(17,) and obs[-1]==0


def test_speed_deadband_ignores_tiny_crossings_but_keeps_the_last_direction():
    env=make_env(.03)
    for action in [-.4,.2]:
        obs,_,_,_,info=env.step([action,0])
        assert abs(env.vehicle_state[3])<.02
        assert obs[-1]==1 and not info['direction_changed']
    _,_,_,_,info=env.step([-.4,0])
    assert env.vehicle_state[3]<-.02 and info['direction_changed']
    assert info['direction_change_count']==1


def test_same_direction_acceleration_and_steering_changes_are_not_penalized():
    env=make_env(.4)
    for action in [[1,1],[-1,-1],[.5,.5],[-.5,-.5],[0,0]]:
        _,_,_,_,info=env.step(action)
        assert env.vehicle_state[3]>.02
        assert info['reward_terms']['direction_change']==0.
        assert set(info['reward_terms'])==set(REWARD_TERMS)


def test_direction_history_is_observable_for_the_same_stopped_physical_state():
    forward=make_env(.1,y=2.995)
    reverse=make_env(-.1,y=3.005)
    a,*_=forward.step([-1,0])
    b,*_=reverse.step([1,0])
    np.testing.assert_allclose(a[:16],b[:16],atol=1e-6)
    assert a[16]==1 and b[16]==-1
    assert forward.step([1,0])[4]['reward_terms']['direction_change']==0.
    assert reverse.step([1,0])[4]['reward_terms']['direction_change']==-20.


def test_configurable_reversal_cost_and_terminal_priority():
    cfg=replace(EnvConfig(),direction_change_penalty=35.,max_episode_steps=1)
    env=make_env(.03,config=cfg)
    _,reward,terminated,truncated,info=env.step([-1,0])
    assert truncated and not terminated
    assert info['reward_terms']['direction_change']==-35.
    assert info['reward_terms']['terminal']==0.
    assert reward==pytest.approx(sum(info['reward_terms'].values()))


def test_success_on_the_last_step_keeps_both_reversal_cost_and_success_reward():
    env=make_env(.03,y=-1.4,config=replace(EnvConfig(),max_episode_steps=1))
    env.hold_count=1
    _,_,terminated,truncated,info=env.step([-.6,0])
    assert terminated and not truncated and info['is_success']
    assert info['reward_terms']['terminal']==100.
    assert info['reward_terms']['direction_change']==-20.


def test_evaluation_records_direction_events_and_penalty_in_trajectory(tmp_path):
    import csv,json,torch
    from parking_rl.evaluation import evaluate_model
    class Reverse:
        num_timesteps=0
        policy=torch.nn.Linear(1,1)
        def predict(self,obs,deterministic=True):
            return np.array([-1.,0.]),None
    output=tmp_path/'eval'
    evaluate_model(Reverse(),replace(EnvConfig(),max_episode_steps=1),output,
                   initial_states=[[0,3.0,math.pi/2,.03,0]])
    with (output/'trajectory_000.csv').open(newline='') as handle:
        rows=list(csv.DictReader(handle))
    assert rows[0]['last_motion_direction']=='1'
    assert rows[1]['last_motion_direction']=='-1' and rows[1]['direction_changed']=='True'
    assert float(rows[1]['reward_direction_change'])==-20.
    assert json.loads((output/'episodes.json').read_text())[0]['direction_change_count']==1


@pytest.mark.parametrize('changes',[{'direction_change_penalty':-1.},
    {'direction_change_penalty':float('inf')},{'direction_deadband':-.01},
    {'direction_deadband':1.2}])
def test_direction_parameters_reject_invalid_values(changes):
    with pytest.raises(ValueError):
        replace(EnvConfig(),**changes)
