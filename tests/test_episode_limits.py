"""Episode caps must reset sampling without turning timeouts into collisions."""
import csv
import json
import math
from dataclasses import replace
import numpy as np
import pytest
import torch
from parking_rl.config import EnvConfig
from parking_rl.env import ParkingEnv
from parking_rl.evaluation import evaluate_model
from parking_rl.training import build_model, train_run


def test_default_episode_truncates_exactly_on_step_10000_and_requires_reset():
    env=ParkingEnv()
    try:
        env.reset(options={'state':[0,8,math.pi/2,0,0]})
        for _ in range(9999):
            _,_,terminated,truncated,_=env.step([1,0])
            assert not terminated and not truncated
        obs,_,terminated,truncated,info=env.step([1,0])
        assert not terminated and truncated
        assert info['termination_reason']=='step_limit' and not info['is_success']
        assert info['control_steps']==10000 and info['sim_time']==1000.
        assert env.observation_space.contains(obs)
        assert info['reward_terms']['terminal']==0.
        assert info['reward_terms']['shaping']==pytest.approx(.033)
        with pytest.raises(RuntimeError):
            env.step([1,0])
        env.reset(options={'state':[0,8,math.pi/2,0,0]})
        assert env.control_steps==0
        assert env.step([1,0])[3] is False
    finally:
        env.close()


@pytest.mark.parametrize('kind',['success','collision','scene_out_of_bounds'])
def test_real_terminal_outcomes_take_priority_on_the_last_allowed_step(kind):
    states={'success':[0,1.4,math.pi/2,0,0],
            'collision':[2.8,5.82,math.pi/2,-1,0],
            'scene_out_of_bounds':[-8.195,8,0,-1,0]}
    env=ParkingEnv(replace(EnvConfig(),max_episode_steps=1000))
    try:
        env.reset(options={'state':states[kind]})
        env.control_steps=999
        env.sim_time=99.9
        env.hold_count=4 if kind=='success' else 0
        _,_,terminated,truncated,info=env.step([1,0])
        assert terminated and not truncated
        assert info['termination_reason']==kind
        assert info['reward_terms']['terminal']==(100. if kind=='success' else -100.)
    finally:
        env.close()


@pytest.mark.parametrize('limit',[0,-1,True,1.5,None])
def test_episode_step_limit_rejects_non_positive_or_non_integer_values(limit):
    with pytest.raises(ValueError):
        replace(EnvConfig(),max_episode_steps=limit)


def test_sac_replay_preserves_the_timeout_and_bootstraps_from_the_real_final_observation(monkeypatch):
    env=ParkingEnv(replace(EnvConfig(),max_episode_steps=1000,image_width=36,image_height=36))
    try:
        model=build_model('sac',env,seed=0,device='cpu')
        # Keep the real collection/replay path; control only random warm-up actions.
        monkeypatch.setattr(env.action_space,'sample',lambda:np.array([1.,0.],dtype=np.float32))
        model.learn(1024)
        replay=model.replay_buffer
        assert replay.dones[999,0]==1 and replay.timeouts[999,0]==1
        assert replay._get_samples(np.array([999])).dones.item()==0
        assert replay.next_observations['state'][999,0,-2]==pytest.approx(100/130)
        assert env.control_steps==24 and model._n_updates==0
    finally:
        env.close()


def test_stationary_evaluation_finishes_with_step_limit_results(tmp_path):
    class StationaryPolicy:
        num_timesteps=0
        policy=torch.nn.Linear(1,1)
        calls=0
        def predict(self,obs,deterministic=True):
            self.calls+=1
            assert self.calls<=2000,'Evaluation ignored the episode step limit'
            return np.array([1.,0.]),None
    model=StationaryPolicy()
    output=tmp_path/'evaluation'
    summary=evaluate_model(model,replace(EnvConfig(),max_episode_steps=1000),output,initial_states=[[0,8,math.pi/2,0,0]]*2)
    assert summary['termination_counts']=={'step_limit':2} and summary['success_rate']==0.
    assert model.calls==2000
    manifest=json.loads((output/'manifest.json').read_text())
    assert manifest['status']=='finished' and manifest['episode_step_limit']==1000
    assert manifest['episode_time_limit']==100.
    rows=json.loads((output/'episodes.json').read_text())
    assert all(r['truncated'] and not r['terminated'] and r['control_steps']==1000 for r in rows)
    with (output/'trajectory_000.csv').open(newline='') as handle:
        trajectory=list(csv.DictReader(handle))
    assert len(trajectory)==1001 and trajectory[-1]['truncated']=='True'
    assert trajectory[-1]['terminated']=='False' and trajectory[-1]['reason']=='step_limit'


def test_training_keeps_collecting_after_episode_caps_and_reports_them(tmp_path,capsys):
    config=replace(EnvConfig(),max_episode_steps=3,image_width=36,image_height=36)
    result=train_run('sac',tmp_path/'run',steps=32,seed=0,device='cpu',config=config)
    rows=[json.loads(row) for row in (tmp_path/'run'/'episodes.jsonl').read_text().splitlines()]
    assert result['actual_environment_steps']==32 and result['status']=='finished'
    assert result['episode_step_limit']==3 and result['episode_time_limit']==pytest.approx(.3)
    assert len(rows)==10 and all(r['termination_reason']=='step_limit' and r['truncated'] for r in rows)
    assert result['unfinished_episode']['control_steps']==2
    assert 'step_limit=100.0%' in capsys.readouterr().out
