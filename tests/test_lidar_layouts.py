"""Contract tests for relative numerical observations and static scene replay."""
from dataclasses import replace
import math
import numpy as np
from shapely.geometry import box
from parking_rl.config import EnvConfig
from parking_rl.env import ParkingEnv
from parking_rl.geometry import Scene, assess_state
from parking_rl.sensors import scan_lidar


def test_bottom_geometry_and_lidar_ignore_target_and_ego():
    cfg = EnvConfig(randomize_layout=False)
    scene = Scene.vertical(cfg)
    np.testing.assert_allclose(scene.goal_state, [0,-6.,math.pi/2,0,0],atol=1e-12)
    assert scene.world.bounds == (-10.,-7.5,10.,7.5)
    np.testing.assert_allclose(scene.target.centroid.coords[0],[0,-4.6],atol=1e-12)
    assert abs(scene.target.bounds[1]-scene.world.bounds[1])<1e-9
    np.testing.assert_allclose([o.centroid.y for o in scene.obstacles],[-4.6,-4.6],atol=1e-12)
    scan = scan_lidar(scene.goal_state, scene, cfg)
    assert len(scan.distances) == 18
    assert scan.distances[0] == 5.  # no hit within the new 5 m sensing range
    assert scan.hit_types[0] == 'none'
    assert min(scan.distances) > 1.8  # own body is never sensed
    short = scan_lidar(scene.goal_state, scene, replace(cfg,lidar_range=1.))
    np.testing.assert_allclose(short.distances, 1.)
    assert set(short.hit_types) == {'none'}


def test_relative_observation_invariant_to_rigid_world_transform():
    cfg = EnvConfig(randomize_layout=False)
    scene = Scene.vertical(cfg)
    state = np.array([0,3,math.pi/2,0,0])
    a,b = ParkingEnv(cfg),ParkingEnv(cfg)
    oa,_ = a.reset(options={'scene':scene.to_dict(),'state':state})
    angle,shift = .47,np.array([11.,-8.])
    rotation = np.array([[math.cos(angle),-math.sin(angle)],
                         [math.sin(angle), math.cos(angle)]])
    moved=state.copy()
    moved[:2]=rotation@state[:2]+shift
    moved[2]+=angle
    ob,_=b.reset(options={'scene':scene.transformed(angle,shift).to_dict(),'state':moved})
    assert oa.shape == (27,)
    np.testing.assert_allclose(oa,ob,atol=1e-6)
    assert a.observation_space.contains(oa)
    _,_,_,_,info=a.step([0,0])
    assert set(info['reward_terms']) == {'shaping','time','terminal','direction_change'}


def test_random_layouts_static_and_exactly_replayable():
    env = ParkingEnv(EnvConfig(randomize_layout=True))
    identifiers=set()
    for seed in range(30):
        obs,info=env.reset(seed=seed)
        snapshot=env.scenario_snapshot()
        identifiers.add(info['layout_id'])
        assert assess_state(env.scene.goal_state,env.scene,env.config)[0] is None
        assert assess_state(env.vehicle_state,env.scene,env.config)[0] is None
        env.step([0,0])
        assert env.scene.to_dict() == snapshot['scene']
        restored,ri=env.reset(options={'scenario':snapshot})
        np.testing.assert_array_equal(obs,restored)
        assert ri['layout_id']==info['layout_id']
        assert env.scenario_snapshot()==snapshot
    assert len(identifiers)>20


def test_rectangular_world_has_no_old_non_drivable_regions():
    env=ParkingEnv(EnvConfig(randomize_layout=False))
    _,info=env.reset(options={'state':[0,-.4,0,0,0]})
    assert not info['scene_out_of_bounds']
    assert 'road_out_of_bounds' not in info
    # The wider horizontal axis admits a body that would leave a 15 m square.
    env.reset(options={'state':[6.3,4.3,0,0,0]})
    assert assess_state(np.array([6.5,4.3,0,0,0]),env.scene,env.config)[0]=='scene_out_of_bounds'


def test_scene_replay_rejects_a_stale_geometry_identifier():
    import pytest
    env=ParkingEnv()
    env.reset(seed=1)
    snapshot=env.scenario_snapshot()
    snapshot['layout_id']='wrong-geometry'
    with pytest.raises(ValueError,match='layout_id'):
        env.reset(options={'scenario':snapshot})


def test_integer_json_goal_centers_support_random_layouts():
    env=ParkingEnv(EnvConfig(goal_center_x=0,goal_center_y=0,randomize_layout=True))
    observation,_=env.reset(seed=1)
    assert env.observation_space.contains(observation)


def test_first_hit_is_nearest_obstacle_not_far_boundary():
    cfg=EnvConfig(lidar_range=10.)
    scene=Scene(box(-7.5,-7.5,7.5,7.5),(box(2,-1,3,1),box(4,-1,5,1)))
    scan=scan_lidar(np.array([-1.4,0,0,0,0]),scene,cfg)
    np.testing.assert_allclose(scan.origin,[0,0],atol=1e-12)
    assert scan.distances[0]==2.
    assert scan.hit_types[0]=='obstacle'
    np.testing.assert_allclose(scan.endpoints[0],[2,0])
    assert scan.distances[9]==7.5 and scan.hit_types[9]=='boundary'


def test_collinear_edge_and_exact_range_hit_are_not_lost():
    cfg=replace(EnvConfig(),lidar_range=2.)
    scene=Scene(box(-7.5,-7.5,7.5,7.5),(box(2,0,3,1),))
    scan=scan_lidar(np.array([-1.4,0,0,0,0]),scene,cfg)
    assert scan.distances[0]==2. and scan.hit_types[0]=='obstacle'
    assert scan.hit_types[9]=='none'


def test_terminal_body_collision_does_not_depend_on_sparse_rays():
    cfg=EnvConfig(randomize_layout=False)
    env=ParkingEnv(cfg)
    env.reset(options={'state':[2.8,-1.58,math.pi/2,-1,0]})
    _,_,terminated,truncated,info=env.step([0,0])
    assert terminated and not truncated and info['termination_reason']=='collision'


def test_heldout_layout_set_can_be_replayed_and_is_distinct_from_training_samples(tmp_path):
    import json
    import torch
    from parking_rl.evaluation import make_scenarios,evaluate_model
    cfg=replace(EnvConfig(),max_episode_steps=2,randomize_layout=True)
    cases=make_scenarios(cfg,episodes=5)
    assert cases==make_scenarios(cfg,episodes=5)
    train=ParkingEnv(cfg)
    ids={train.reset(seed=i)[1]['layout_id'] for i in range(20)}
    assert not ids&{case['layout_id'] for case in cases}
    class Idle:
        num_timesteps=0
        policy=torch.nn.Linear(1,1)
        def predict(self,obs,deterministic=True):
            return np.array([0.,0.]),None
    result=evaluate_model(Idle(),cfg,tmp_path/'eval',scenarios=cases)
    assert result['termination_counts']=={'step_limit':5}
    saved=json.loads((tmp_path/'eval'/'scenarios.json').read_text())
    assert saved==cases
    for case in saved:
        _,info=train.reset(options={'scenario':case})
        assert info['layout_id']==case['layout_id']
