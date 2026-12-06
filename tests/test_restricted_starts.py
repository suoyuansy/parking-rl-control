"""Restricted reset bounds and training-budget provenance."""
import inspect
import json
import math
import sys
from collections import Counter
from dataclasses import replace
import numpy as np
import pytest
from parking_rl.config import EnvConfig
from parking_rl.env import ParkingEnv
from parking_rl.geometry import parking_errors
from parking_rl import training


def test_restricted_samples_stay_in_near_or_side_corridors_with_bounded_headings():
    env=ParkingEnv()
    counts=Counter()
    signs=set()
    for seed in range(400):
        obs,info=env.reset(seed=seed)
        offset,_=parking_errors(env.vehicle_state,env.scene,env.config)
        along,lateral=float(offset[0]),-float(offset[1])
        region=info['start_region']
        assert region in ('near','side')
        counts[region]+=1
        signs.add((region,int(np.sign(along))))
        theta=env.vehicle_state[2]
        goal=env.scene.goal_state[2]
        if region=='near':
            assert abs(lateral)<=.25+1e-9 and 1.-1e-9<=abs(along)<=3.5+1e-9
            assert info['heading_error_rad']<=math.radians(10)+1e-9
        else:
            assert 3.8-1e-9<=abs(lateral)<=5.2+1e-9
            assert 3.8-1e-9<=abs(along)<=4.8+1e-9
            expected=goal-np.sign(lateral)*math.pi/2
            error=math.atan2(math.sin(theta-expected),math.cos(theta-expected))
            assert abs(error)<=math.radians(15)+1e-9
        assert env.vehicle_state[3]==0. and env.vehicle_state[4]==0.
        assert not info['collision'] and not info['scene_out_of_bounds']
        assert env.observation_space.contains(obs)
    assert .5<counts['near']/400<.7
    assert signs=={('near',-1),('near',1),('side',-1),('side',1)}


def test_training_python_default_budget_is_two_million_interactions():
    assert inspect.signature(training.train_run).parameters['steps'].default==2_000_000


def test_cli_uses_the_same_default_budget_without_starting_training(monkeypatch,tmp_path):
    from parking_rl.__main__ import main
    captured={}
    def fake_run(*args,**kwargs):
        captured.update(kwargs)
        return {}
    monkeypatch.setattr(training,'train_run',fake_run)
    monkeypatch.setattr(sys,'argv',['parking-rl','train','--algorithm','sac','--output',str(tmp_path/'unused')])
    main()
    assert captured['steps']==2_000_000


def test_fresh_run_records_the_actual_restricted_sampler(tmp_path):
    result=training.train_run('sac',tmp_path/'run',steps=32,device='cpu',config=replace(EnvConfig(),max_episode_steps=2))
    sampling=result['initial_state_sampling']
    assert sampling['name']=='restricted-near-side-v1'
    assert sampling['near_probability']==.6
    assert sampling['near_distance']==[1.,3.5]
    assert sampling['side_distance']==[3.8,4.8]
    saved=json.loads((tmp_path/'run'/'manifest.json').read_text())
    assert saved['initial_state_sampling']==sampling
