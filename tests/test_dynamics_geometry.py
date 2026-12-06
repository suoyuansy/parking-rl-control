"""Independent numerical and geometry fixtures for the vehicle contract."""
import math
from dataclasses import replace
import numpy as np
import pytest
from shapely.geometry import Polygon, box
from parking_rl.config import EnvConfig
from parking_rl.dynamics import integrate, physical_action
from parking_rl.geometry import Scene, footprint, assess_polygon, assess_state


def test_constant_acceleration_matches_analytic_distance():
    z = np.array([0., 8., 0., 0., 0.])
    for _ in range(100):
        z = integrate(z, np.array([-1., 0.]), .01, 2.6)
    np.testing.assert_allclose(z, [-.5, 8., 0., -1., 0.], atol=1e-10)


def test_reverse_positive_steering_reduces_heading():
    z = integrate(np.array([0., 8., 0., -1., .3]), np.zeros(2), .1, 2.6)
    assert z[2] == pytest.approx(-.1 * math.tan(.3) / 2.6)


def test_feasible_action_endpoints_limit_forward_acceleration_and_steering():
    cfg = EnvConfig()
    u = physical_action(np.array([0., 8., 0., 1.19, .59]), np.ones(2), cfg)
    np.testing.assert_allclose(u, [1/30, 1/30], atol=1e-12)
    np.testing.assert_allclose(physical_action(np.array([0.,8.,0.,0.,0.]), np.zeros(2), cfg), [0.,0.])


def test_feasible_mapping_makes_the_old_stalled_action_reverse_and_recenter():
    cfg=EnvConfig()
    state=np.array([.4237489877,2.9388405021,1.9588083904,0.,-.6])
    control=physical_action(state,[-.5,-.5],cfg)
    np.testing.assert_allclose(control,[-.5,.125],atol=1e-12)
    updated=integrate(state,control,cfg.control_dt,cfg.wheelbase)
    assert updated[3]==pytest.approx(-.15)
    assert updated[4]==pytest.approx(-.5625)
    assert np.linalg.norm(updated[:2]-state[:2])>0.001


@pytest.mark.parametrize('speed,steering,expected_low,expected_high',[
    (0.,-.6,[-1.,0.],[1.,.5]),
    (-1.2,.6,[0.,-.5],[1.,0.]),
    (-.6,0.,[-1.,-.5],[1.,.5]),
    (-.01,.59,[-1.,-.5],[1.,1/30]),
])
def test_feasible_mapping_covers_the_interval_without_a_clipped_plateau(speed,steering,expected_low,expected_high):
    cfg=EnvConfig()
    state=np.array([0.,8.,0.,speed,steering])
    controls=np.array([physical_action(state,[q,q],cfg) for q in [-1.,-.5,0.,.5,1.]])
    np.testing.assert_allclose(controls[0],expected_low,atol=1e-12)
    np.testing.assert_allclose(controls[-1],expected_high,atol=1e-12)
    assert np.all(np.diff(controls,axis=0)>0)
    np.testing.assert_allclose(controls[2],(np.array(expected_low)+expected_high)/2,atol=1e-12)
    for control in controls:
        updated=integrate(state,control,cfg.control_dt,cfg.wheelbase)
        assert cfg.v_min-1e-12<=updated[3]<=cfg.v_max+1e-12
        assert abs(updated[4])<=cfg.steering_max+1e-12


def test_feasible_mapping_clips_only_the_normalized_action_domain():
    state=np.array([0.,8.,0.,0.,-.6])
    np.testing.assert_allclose(physical_action(state,[2.,-3.],EnvConfig()),[1.,0.])


def test_car_reference_is_rear_axle():
    poly = footprint(np.array([4.5,8.5,0.,0.,0.]), EnvConfig())
    assert poly.bounds == pytest.approx((3.7,7.6,8.1,9.4))


def test_front_outside_world_fails_even_with_rear_axle_inside():
    assert assess_state(np.array([6.,8.,0.,0.,0.]), Scene.vertical(), EnvConfig())[0] == 'scene_out_of_bounds'


def test_crossing_edges_are_collision_without_contained_corners():
    scene = Scene(box(-5,-5,5,5), (box(-.3,-2,.3,2),))
    assert assess_polygon(box(-2,-.3,2,.3), scene)[0] == 'collision'


def test_full_polygon_check_rejects_edge_crossing_in_a_nonconvex_world():
    road = box(0,0,3,1).union(box(0,0,1,3))
    scene = Scene(road, ())
    diamond = Polygon([(0,1),(1,0),(2,1),(1,2)])
    assert assess_polygon(diamond, scene)[0] == 'scene_out_of_bounds'


def test_goal_and_initial_car_are_geometrically_legal():
    for state in [[3.3,4.3,0,0,0], [0,-1.4,math.pi/2,0,0]]:
        assert assess_state(np.array(state), Scene.vertical(), EnvConfig())[0] is None


@pytest.mark.parametrize('changes',[{'v_max':-.1},{'goal_center_x':float('nan')},{'randomize_layout':1}])
def test_config_rejects_values_incompatible_with_reset_or_geometry(changes):
    with pytest.raises(ValueError):
        replace(EnvConfig(),**changes)
