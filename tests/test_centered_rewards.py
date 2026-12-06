"""User-facing contracts for center goals, symmetric parking and sensed risks."""
from dataclasses import replace
import math
import numpy as np
import pytest
from parking_rl.config import EnvConfig
from parking_rl.env import ParkingEnv
from parking_rl.geometry import Scene, footprint
from shapely.geometry import box


def at_center(center=(0.,0.),heading=math.pi/2,speed=0.,steering=0.):
    c=EnvConfig()
    offset=(c.front-c.rear)/2
    return np.array([center[0]-offset*math.cos(heading),
                     center[1]-offset*math.sin(heading),heading,speed,steering])


def centered_env(**changes):
    return ParkingEnv(replace(EnvConfig(),goal_center_y=0.,**changes))


def test_default_scene_is_centered_and_has_eight_rays_in_seventeen_inputs():
    env=ParkingEnv()
    obs,info=env.reset(seed=123)
    np.testing.assert_allclose(env.scene.target.centroid.coords[0],[0,0],atol=1e-12)
    np.testing.assert_allclose([o.centroid.y for o in env.scene.obstacles],[0,0],atol=1e-12)
    assert obs.shape==(17,) and len(info['lidar_distances_m'])==8
    assert env.observation_space.contains(obs)


@pytest.mark.parametrize('heading',[math.pi/2,-math.pi/2,3*math.pi/2])
def test_both_nose_directions_finish_in_two_low_speed_frames_without_wheel_centering(heading):
    env=centered_env()
    obs,info=env.reset(options={'state':at_center(heading=heading,steering=.4)})
    assert info['position_error_m']==pytest.approx(0.,abs=1e-12)
    assert info['heading_error_rad']==pytest.approx(0.,abs=1e-12)
    assert obs[0]==pytest.approx(0.,abs=1e-12) and obs[1]==pytest.approx(0.,abs=1e-12)
    assert obs[2]==pytest.approx(0.,abs=1e-6) and obs[3]==pytest.approx(1.)
    for k in range(2):
        obs,_,done,truncated,info=env.step([0,0])
        assert not truncated and done is (k==1)
        assert obs[7]==pytest.approx((k+1)/2)
    assert info['is_success']


def test_success_accepts_a_center_offset_but_rejects_excess_speed_and_heading():
    env=centered_env()
    env.reset(options={'state':at_center((0.,.25))})
    env.step([0,0])
    assert env.step([0,0])[4]['is_success']
    for z in [at_center(speed=.06),at_center(heading=math.pi/2+math.radians(11)),at_center((.31,0.))]:
        env.reset(options={'state':z})
        for _ in range(2):
            obs,_,done,_,info=env.step([0,0])
            assert not done and not info['is_success'] and obs[7]==0.


def test_bad_frame_resets_the_two_frame_success_counter():
    env=centered_env()
    env.reset(options={'state':at_center()})
    assert not env.step([0,0])[2] and env.hold_count==1
    assert not env.step([1,0])[2] and env.hold_count==0
    assert not env.step([-1,0])[2] and env.hold_count==1
    assert env.step([0,0])[4]['is_success']


def test_aligned_center_cost_matches_reference_and_is_nose_tail_symmetric():
    env=centered_env()
    terms=[]
    for heading in [math.pi/2,-math.pi/2]:
        env.reset(options={'state':at_center((.5,1.),heading)})
        _,_,_,_,info=env.step([0,0])
        terms.append(info['reward_terms'])
        assert terms[-1]['pose']==pytest.approx(-math.sqrt(1.5)*.1)
    assert terms[0]==pytest.approx(terms[1],abs=1e-10)


def test_observation_and_reward_are_invariant_to_world_rotation_and_translation():
    a,b=centered_env(),centered_env()
    a.reset(options={'state':at_center((.4,1.))})
    scene=a.scene
    angle,shift=.47,np.array([11.,-8.])
    z=a.vehicle_state.copy()
    rotation=np.array([[math.cos(angle),-math.sin(angle)],[math.sin(angle),math.cos(angle)]])
    z[:2]=rotation@z[:2]+shift
    z[2]+=angle
    b.reset(options={'scene':scene.transformed(angle,shift).to_dict(),'state':z})
    oa,ra,*_=a.step([0,0])
    ob,rb,*_=b.step([0,0])
    np.testing.assert_allclose(oa,ob,atol=1e-6)
    assert ra==pytest.approx(rb,abs=1e-10)


def test_slot_overlap_penalizes_speed_in_both_directions_but_not_outside():
    costs=[]
    for speed in [0.,.6,-.6]:
        env=centered_env()
        env.reset(options={'state':at_center(speed=speed)})
        info=env.step([0,0])[4]
        costs.append(info['reward_terms']['parking_speed'])
    assert costs[0]==0. and costs[1]==pytest.approx(-.1) and costs[2]==pytest.approx(costs[1])
    env=centered_env()
    env.reset(options={'state':at_center((0.,6.),heading=0.,speed=.6)})
    assert env.step([0,0])[4]['reward_terms']['parking_speed']==0.


def test_detected_boundary_is_penalized_more_when_closer_and_no_hit_is_free():
    costs=[]
    for center in [(0.,0.),(0.,5.8),(0.,6.5)]:
        env=centered_env()
        heading=math.pi/2 if center[1]==0. else 0.
        env.reset(options={'state':at_center(center,heading=heading)})
        info=env.step([0,0])[4]
        costs.append(info['reward_terms']['boundary'])
    assert costs[0]==0. and costs[2]<costs[1]<0.


def test_near_car_cost_uses_body_clearance_and_allows_normal_slot_clearance():
    costs=[]
    for x in [0.,.75,.99]:
        env=centered_env()
        env.reset(options={'state':at_center((x,0.))})
        info=env.step([0,0])[4]
        assert not info['collision']
        costs.append(info['reward_terms']['near_obstacle'])
    assert costs[0]==0. and costs[2]<costs[1]<0.


def test_new_scan_rewards_use_the_post_motion_measurement():
    env=centered_env()
    env.reset(options={'state':at_center((.75,0.),heading=math.pi/2,speed=.5)})
    _,reward,_,_,info=env.step([0,0])
    np.testing.assert_array_equal(info['lidar_distances_m'],env.lidar_scan.distances)
    assert reward==pytest.approx(sum(info['reward_terms'].values()))
    assert set(info['reward_terms'])=={'shaping','pose','parking_speed','boundary','near_obstacle','time','direction_change','terminal'}


def test_wider_start_sampling_covers_world_and_both_sides_without_invalid_spawns():
    env=centered_env()
    centers,headings,regions=[],[],set()
    layouts=set()
    for seed in range(300):
        _,info=env.reset(seed=seed)
        z=info['vehicle_state']
        centers.append(np.array(footprint(z,env.config).centroid.coords[0]))
        headings.append(z[2])
        regions.add(info['start_region'])
        layouts.add(info['layout_id'])
        assert not info['collision'] and not info['scene_out_of_bounds']
        assert not (info['position_error_m']<=env.config.position_tolerance and
                    info['heading_error_rad']<=env.config.heading_tolerance and
                    env.scene.target.covers(footprint(z,env.config)))
    centers=np.asarray(centers)
    assert centers[:,0].min()<-5 and centers[:,0].max()>5
    assert centers[:,1].min()<-4 and centers[:,1].max()>4
    assert {'near','side','global'}==regions and len(layouts)==1
    assert sum(math.cos(t)<0 for t in headings)>50


def test_boundary_hit_exactly_at_range_is_charged_but_no_hit_is_not():
    env=centered_env()
    base=env.scene
    scene=Scene(box(-10,-10,5,10),(),base.target,base.goal_state)
    env.reset(options={'scene':scene.to_dict(),'state':at_center()})
    _,_,_,_,info=env.step([0,0])
    assert 'boundary' in env.lidar_scan.hit_types
    assert info['reward_terms']['boundary']==pytest.approx(-.02)
    assert info['reward_terms']['near_obstacle']==0.
    scene=Scene(box(-10,-10,6,10),(),base.target,base.goal_state)
    env.reset(options={'scene':scene.to_dict(),'state':at_center()})
    assert env.step([0,0])[4]['reward_terms']['boundary']==0.


def test_one_post_motion_scan_is_shared_by_reward_and_next_observation(monkeypatch):
    import parking_rl.env as module
    calls=[]
    original=module.scan_lidar
    def counted_scan(state,scene,config):
        calls.append(state.copy())
        return original(state,scene,config)
    env=centered_env()
    env.reset(options={'state':at_center((0.,3.5),speed=.4)})
    monkeypatch.setattr(module,'scan_lidar',counted_scan)
    obs,_,_,_,info=env.step([0,0])
    assert len(calls)==1
    np.testing.assert_array_equal(calls[0],info['vehicle_state'])
    np.testing.assert_allclose(obs[8:16],env.lidar_scan.distances/env.config.lidar_range,atol=1e-7)


@pytest.mark.parametrize('key',['shaping_weight','pose_penalty','parking_speed_penalty',
                               'boundary_penalty','obstacle_penalty'])
def test_reward_weights_allow_zero_and_reject_negative_or_nonfinite_values(key):
    assert getattr(replace(EnvConfig(),**{key:0.}),key)==0.
    for value in [-1.,float('nan'),float('inf')]:
        with pytest.raises(ValueError):
            replace(EnvConfig(),**{key:value})


@pytest.mark.parametrize('value',[0.,-1.,float('nan'),float('inf')])
def test_near_obstacle_threshold_must_be_finite_positive(value):
    with pytest.raises(ValueError):
        replace(EnvConfig(),obstacle_clearance=value)


def test_evaluation_exports_all_reward_terms_and_exactly_eight_ranges(tmp_path):
    import csv
    import json
    import torch
    from parking_rl.evaluation import evaluate_model
    class Idle:
        num_timesteps=0
        policy=torch.nn.Linear(1,1)
        def predict(self,obs,deterministic=True):
            assert obs.shape==(17,)
            return np.zeros(2),None
    output=tmp_path/'evaluation'
    result=evaluate_model(Idle(),replace(EnvConfig(),max_episode_steps=2),output,
                          initial_states=[at_center((0.,3.5)).tolist()])
    assert result['termination_counts']=={'step_limit':1}
    manifest=json.loads((output/'manifest.json').read_text())
    assert manifest['observation_schema']=='relative-center-axis-8+lidar-8+last-motion-direction'
    with (output/'trajectory_000.csv').open(newline='') as handle:
        rows=list(csv.DictReader(handle))
    assert len([k for k in rows[0] if k.startswith('lidar_')])==8
    for term in ['pose','parking_speed','boundary','near_obstacle']:
        assert 'reward_'+term in rows[0]
    assert float(rows[1]['reward'])==pytest.approx(sum(float(v) for k,v in rows[1].items() if k.startswith('reward_')))


def test_removed_wheel_centering_config_explains_the_new_success_definition(tmp_path):
    from parking_rl.config import load_config
    path=tmp_path/'old.json'
    path.write_text('{"steering_tolerance":0.15}',encoding='utf-8')
    with pytest.raises(ValueError,match='steering_tolerance'):
        load_config(path)
