"""Gymnasium parking environment."""
import gymnasium as gym
from gymnasium import spaces
import math
import time
import numpy as np
from .config import EnvConfig, LIDAR_RAYS
from .dynamics import integrate, physical_action
from .geometry import Scene, footprint, assess_state, body_center, parking_errors
from .rendering import display_frame
from .sensors import scan_lidar
from .rewards import pose_cost, running_penalties


class ParkingEnv(gym.Env):
    metadata = {'render_modes':['rgb_array','human'],'render_fps':10}

    def __init__(self, config=None, render_mode=None):
        if render_mode not in (None,'rgb_array','human'):
            raise ValueError('Unknown render mode')
        self.config = config or EnvConfig()
        c = self.config
        self.scene = Scene.vertical(c)
        self.render_mode = render_mode
        self.action_space = spaces.Box(-1.,1.,shape=(2,),dtype=np.float32)
        self.observation_space = spaces.Box(
            np.array([-1,-1,-1,-1,-1,-1,0,0]+[0]*LIDAR_RAYS+[-1],dtype=np.float32),
            np.ones(9+LIDAR_RAYS,dtype=np.float32))
        self._done = True
        self._viewer_created = False
        self._viewer_closed = False
        self._last_display_time = 0.
        self._pending_terminal_frame = None
        self.episode_id = 0
        self.mode_label = 'check'

    def _sample(self):
        """Sample legal candidates in the goal frame; rejection checks the whole body."""
        rng=self.np_random
        goal=np.asarray(self.scene.goal_state)
        center=np.asarray(self.scene.target.centroid.coords[0])
        theta=goal[2]
        forward=np.array([math.cos(theta),math.sin(theta)])
        right=np.array([math.sin(theta),-math.cos(theta)])
        region=rng.random()
        if region<.3:
            lateral=rng.uniform(-.4,.4)
            along=rng.choice([-1,1])*rng.uniform(1.,4.)
            heading=theta+rng.choice([0.,math.pi])+rng.uniform(-math.pi/12,math.pi/12)
            self.start_region='near'
        elif region<.6:
            side=rng.choice([-1,1])
            lateral,along=side*rng.uniform(3.,6.),rng.uniform(-5.,5.)
            heading=theta-side*math.pi/2+rng.uniform(-math.pi/6,math.pi/6)
            self.start_region='side'
        else:
            xmin,ymin,xmax,ymax=self.scene.world.bounds
            center=rng.uniform([xmin,ymin],[xmax,ymax])
            heading=rng.uniform(-math.pi,math.pi)
            self.start_region='global'
        if self.start_region!='global':
            center=center+lateral*right+along*forward
        offset=(self.config.front-self.config.rear)/2
        rear=center-offset*np.array([math.cos(heading),math.sin(heading)])
        return np.r_[rear,heading,0.,0.]

    def scenario_snapshot(self):
        return {'scene':self.scene.to_dict(),'initial_state':self._initial_state.tolist(),
                'start_region':self.start_region,'layout_id':self.scene.layout_id}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        opts = options or {}
        unknown = set(opts)-{'state','scene','scenario'}
        if unknown:
            raise ValueError(f'Unknown reset options: {", ".join(sorted(unknown))}')
        replay_region=None
        if 'scenario' in opts:
            if len(opts)!=1:
                raise ValueError('scenario cannot be combined with state or scene')
            snapshot=opts['scenario']
            replay_region=snapshot.get('start_region','explicit')
            opts={'scene':snapshot['scene'],'state':snapshot['initial_state']}
        explicit = 'state' in opts
        if 'scene' in opts:
            self.scene=Scene.from_dict(opts['scene'])
            if 'scenario' in (options or {}) and snapshot.get('layout_id')!=self.scene.layout_id:
                raise ValueError('Scenario layout_id does not match the serialized geometry')
        else:
            rng=self.np_random if self.config.randomize_layout and not explicit else None
            self.scene=Scene.vertical(self.config,rng)
        if (self.scene.target is None or
            not self.scene.target.covers(footprint(self.scene.goal_state,self.config)) or
            assess_state(self.scene.goal_state,self.scene,self.config)[0] is not None):
            raise ValueError('Scene goal must fit its target and be collision-free inside the world')
        self.start_region=replay_region or 'explicit'
        for _ in range(1000):
            z = np.asarray(opts['state'] if explicit else self._sample(),dtype=np.float64)
            valid = z.shape==(5,) and np.all(np.isfinite(z))
            if valid:
                valid = self.config.v_min-1e-9<=z[3]<=self.config.v_max+1e-9 and abs(z[4])<=self.config.steering_max+1e-9
            if valid:
                reason,geometry = assess_state(z,self.scene,self.config)
                valid = reason is None
            if valid and not explicit:
                offset,angle=parking_errors(z,self.scene,self.config)
                already_parked=(np.linalg.norm(offset)<=self.config.position_tolerance
                                and abs(angle)<=self.config.heading_tolerance
                                and self.scene.target.covers(footprint(z,self.config)))
                valid=not already_parked
            if valid:
                break
            if explicit:
                raise ValueError('Initial state is non-finite, out of bounds or in collision')
        else:
            raise ValueError('Could not sample a valid initial state')
        self.vehicle_state = z.copy()
        self._initial_state = z.copy()
        self.episode_id += 1
        self.sim_time = 0.
        self.control_steps = 0
        self.hold_count = 0
        self.last_motion_direction = self._motion_direction(z[3])
        self.last_direction_changed = False
        self.direction_change_count = 0
        self.episode_return = 0.
        self.min_clearance = geometry['obstacle_clearance_m']
        self.max_violation = 0.
        self.max_speed_violation = 0.
        self.max_steering_violation = 0.
        self.trajectory = [z[:2].copy()]
        self._done = False
        observation=self._observation()
        self.last_info = self._info(None,geometry,np.zeros(2),{},0.)
        return observation,self.last_info.copy()

    def _errors(self):
        offset,angle=parking_errors(self.vehicle_state,self.scene,self.config)
        return float(np.linalg.norm(offset)),angle

    def _motion_direction(self,speed):
        threshold=self.config.direction_deadband+1e-9
        return 1 if speed>threshold else (-1 if speed<-threshold else 0)

    def _potential(self):
        return -pose_cost(self.vehicle_state,self.scene,self.config)

    def _observation(self):
        c=self.config
        z=self.vehicle_state
        goal=self.scene.goal_state
        dx,dy=np.asarray(self.scene.target.centroid.coords[0])-body_center(z,c)
        ct,st=math.cos(z[2]),math.sin(z[2])
        angle=2*(goal[2]-z[2])
        self.lidar_scan=scan_lidar(z,self.scene,c)
        values=[(ct*dx+st*dy)/c.position_scale,(-st*dx+ct*dy)/c.position_scale,
                math.sin(angle),math.cos(angle),z[3]/(c.v_max if z[3]>=0 else abs(c.v_min)),z[4]/c.steering_max,
                self.sim_time/(self.sim_time+c.time_observation_scale),self.hold_count/c.hold_steps,
                *(self.lidar_scan.distances/c.lidar_range),self.last_motion_direction]
        return np.clip(np.asarray(values,dtype=np.float32),self.observation_space.low,self.observation_space.high)

    def _time_penalty(self,start,end):
        """Integrate a linearly growing cost rate, capped in strength, not duration."""
        c = self.config
        if c.time_penalty_growth==0:
            return -c.time_penalty_initial*(end-start)
        cap_time = (c.time_penalty_max-c.time_penalty_initial)/c.time_penalty_growth
        ramp_end = min(end,max(start,cap_time))
        ramp_cost = (c.time_penalty_initial+c.time_penalty_growth*(start+ramp_end)/2)*(ramp_end-start)
        return -(ramp_cost+c.time_penalty_max*(end-ramp_end))

    def _info(self,reason,geometry,control,terms,reward):
        distance,angle = self._errors()
        return {**geometry,'is_success':reason=='success','termination_reason':reason,
                'terminated':reason not in (None,'step_limit'),'truncated':reason=='step_limit',
                'vehicle_state':self.vehicle_state.copy(),'sim_time':self.sim_time,
                'control_steps':self.control_steps,
                'position_error_m':distance,'heading_error_rad':abs(angle),
                'physical_action':control.copy(),'reward_terms':terms,'reward':float(reward),
                'episode_return':self.episode_return,
                'min_obstacle_clearance_m':self.min_clearance,'max_state_violation':self.max_violation,
                'max_speed_violation_mps':self.max_speed_violation,
                'max_steering_violation_rad':self.max_steering_violation,
                'mode':self.mode_label,'episode_id':self.episode_id,
                'last_motion_direction':self.last_motion_direction,
                'direction_changed':self.last_direction_changed,'direction_change_count':self.direction_change_count,
                'layout_id':self.scene.layout_id,'start_region':self.start_region,
                'lidar_distances_m':self.lidar_scan.distances.copy(),
                **({'scenario':self.scenario_snapshot()} if reason is not None else {})}

    def step(self,action):
        if self._done:
            raise RuntimeError('Call reset before stepping a new or finished episode')
        c = self.config
        control = physical_action(self.vehicle_state,action,c)
        before = self._potential()
        start_time = self.sim_time
        elapsed = c.control_dt
        self.vehicle_state = integrate(self.vehicle_state,control,elapsed,c.wheelbase)
        direction=self._motion_direction(self.vehicle_state[3])
        self.last_direction_changed=direction!=0 and self.last_motion_direction!=0 and direction!=self.last_motion_direction
        if self.last_direction_changed:
            self.direction_change_count+=1
        if direction!=0:
            self.last_motion_direction=direction
        self.control_steps += 1
        self.sim_time = self.control_steps*c.control_dt
        reason,geometry = assess_state(self.vehicle_state,self.scene,c)
        clearance=geometry['obstacle_clearance_m']
        if clearance is not None:
            self.min_clearance=clearance if self.min_clearance is None else min(self.min_clearance,clearance)
        v,delta = self.vehicle_state[3:]
        violation = max(c.v_min-v,v-c.v_max,abs(delta)-c.steering_max,0.)
        self.max_violation = max(self.max_violation,float(violation))
        self.max_speed_violation=max(self.max_speed_violation,float(max(c.v_min-v,v-c.v_max,0.)))
        self.max_steering_violation=max(self.max_steering_violation,float(max(abs(delta)-c.steering_max,0.)))
        distance,angle = self._errors()
        body=footprint(self.vehicle_state,c)
        overlap=float(np.clip(self.scene.target.intersection(body).area/body.area,0.,1.))
        within_goal = (reason is None and self.scene.target.covers(body)
                       and distance<=c.position_tolerance and abs(angle)<=c.heading_tolerance
                       and abs(self.vehicle_state[3])<=c.speed_tolerance)
        self.hold_count = self.hold_count+1 if within_goal else 0
        if reason is None and self.hold_count>=c.hold_steps:
            reason = 'success'
        terminated = reason is not None
        truncated = not terminated and self.control_steps>=c.max_episode_steps
        if truncated:
            reason = 'step_limit'
        self._done = terminated or truncated
        observation = self._observation()
        terms = {'shaping':c.shaping_weight*(c.gamma*(0. if terminated else self._potential())-before),
                 **running_penalties(self.vehicle_state,self.scene,c,self.lidar_scan,overlap),
                 'time':self._time_penalty(start_time,self.sim_time),
                 'direction_change':-c.direction_change_penalty if self.last_direction_changed else 0.,
                 'terminal':100. if reason=='success' else (-100. if terminated else 0.)}
        reward = float(sum(terms.values()))
        self.episode_return += reward
        self.trajectory.append(self.vehicle_state[:2].copy())
        self.last_info = self._info(reason,geometry,control,terms,reward)
        if self._done and self.render_mode=='human' and not self._viewer_closed:
            self._pending_terminal_frame=display_frame(self.vehicle_state,self.scene,c,self.last_info,self.trajectory)
        return observation,reward,terminated,truncated,self.last_info.copy()

    def render(self):
        if self.render_mode is None or not hasattr(self,'vehicle_state'):
            return None
        if self.render_mode=='rgb_array':
            return display_frame(self.vehicle_state,self.scene,self.config,self.last_info,self.trajectory)
        if self._viewer_closed or time.monotonic()-self._last_display_time<.1:
            return None
        import cv2
        title = 'Parking RL - training scene'
        if self._viewer_created:
            try:
                if cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1:
                    self.close()
                    return None
            except cv2.error:
                self.close()
                return None
        frame = self._pending_terminal_frame
        if frame is None:
            frame = display_frame(self.vehicle_state,self.scene,self.config,self.last_info,self.trajectory)
        self._pending_terminal_frame=None
        cv2.imshow(title,cv2.cvtColor(frame,cv2.COLOR_RGB2BGR))
        self._viewer_created = True
        self._last_display_time = time.monotonic()
        if cv2.waitKey(1)&0xff==ord('q'):
            self.close()
        return None

    def close(self):
        if self._viewer_created:
            import cv2
            try:
                cv2.destroyWindow('Parking RL - training scene')
            except cv2.error:
                pass
        self._viewer_created = False
        self._viewer_closed = True
