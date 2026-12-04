"""Gymnasium parking environment."""
import gymnasium as gym
from gymnasium import spaces
import math
import time
import numpy as np
from .config import EnvConfig
from .dynamics import integrate, physical_action
from .geometry import Scene, footprint, assess_state
from .rendering import gray_image, display_frame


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
        self.observation_space = spaces.Dict({
            'image': spaces.Box(0,255,shape=(1,c.image_height,c.image_width),dtype=np.uint8),
            'state': spaces.Box(np.array([-1,-1,-1,-1,0,0],dtype=np.float32),np.ones(6,dtype=np.float32))})
        self._done = True
        self._viewer_created = False
        self._viewer_closed = False
        self._last_display_time = 0.
        self._pending_terminal_frame = None
        self.episode_id = 0
        self.mode_label = 'check'

    def _sample(self):
        """Mix the three initial-state regions equally; split aisle starts by side."""
        rng = self.np_random
        region = rng.integers(3)
        if region==0:
            return np.array([rng.uniform(-.15,.15),rng.uniform(3.5,5.5),rng.uniform(85,95)*math.pi/180,0,0])
        if region==1:
            return np.array([rng.uniform(-.5,.5),rng.uniform(4.5,7),rng.uniform(75,105)*math.pi/180,0,0])
        z = np.array([rng.uniform(4.2,4.8),rng.uniform(8.5,9.3),rng.uniform(-5,5)*math.pi/180,0,0])
        if rng.random()<.5:
            z[0],z[2] = -z[0],math.pi-z[2]
        return z

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        opts = options or {}
        unknown = set(opts)-{'state'}
        if unknown:
            raise ValueError(f'Unknown reset options: {", ".join(sorted(unknown))}')
        explicit = 'state' in opts
        for _ in range(1000):
            z = np.asarray(opts['state'] if explicit else self._sample(),dtype=np.float64)
            valid = z.shape==(5,) and np.all(np.isfinite(z))
            if valid:
                valid = self.config.v_min-1e-9<=z[3]<=self.config.v_max+1e-9 and abs(z[4])<=self.config.steering_max+1e-9
            if valid:
                reason,geometry = assess_state(z,self.scene,self.config)
                valid = reason is None
            if valid:
                break
            if explicit:
                raise ValueError('Initial state is non-finite, out of bounds or in collision')
        else:
            raise ValueError('Could not sample a valid initial state')
        self.vehicle_state = z.copy()
        self.episode_id += 1
        self.sim_time = 0.
        self.integration_steps = 0
        self.control_steps = 0
        self.hold_count = 0
        self.previous_control = np.zeros(2)
        self.episode_return = 0.
        self.min_clearance = geometry['obstacle_clearance_m']
        self.max_violation = 0.
        self.max_speed_violation = 0.
        self.max_steering_violation = 0.
        self.trajectory = [z[:2].copy()]
        self._done = False
        self.last_info = self._info(None,geometry,np.zeros(2),{},0.)
        return self._observation(),self.last_info.copy()

    def _errors(self):
        z,c = self.vehicle_state,self.config
        angle = math.atan2(math.sin(z[2]-c.goal_heading),math.cos(z[2]-c.goal_heading))
        return math.hypot(z[0]-c.goal_x,z[1]-c.goal_y),angle

    def _potential(self):
        distance,angle = self._errors()
        return -(min(distance/10,2)+.5*(1-math.cos(angle)))

    def _observation(self):
        c = self.config
        scalars = np.array([self.vehicle_state[3]/abs(c.v_min),self.vehicle_state[4]/c.steering_max,
                           self.previous_control[0]/c.acceleration_max,self.previous_control[1]/c.omega_max,
                           self.sim_time/(self.sim_time+c.time_observation_scale),
                           self.hold_count/c.hold_steps],dtype=np.float32)
        return {'image':gray_image(self.vehicle_state,self.scene,c)[None], 'state':scalars}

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
                'vehicle_state':self.vehicle_state.copy(),'sim_time':self.sim_time,
                'integration_steps':self.integration_steps,
                'position_error_m':distance,'heading_error_rad':abs(angle),
                'physical_action':control.copy(),'reward_terms':terms,'reward':float(reward),
                'episode_return':self.episode_return,
                'min_obstacle_clearance_m':self.min_clearance,'max_state_violation':self.max_violation,
                'max_speed_violation_mps':self.max_speed_violation,
                'max_steering_violation_rad':self.max_steering_violation,
                'mode':self.mode_label,'episode_id':self.episode_id}

    def step(self,action):
        if self._done:
            raise RuntimeError('Call reset before stepping a new or finished episode')
        c = self.config
        control = physical_action(self.vehicle_state,action,c)
        before = self._potential()
        start_time = self.sim_time
        executed_substeps = 0
        reason = None
        for _ in range(round(c.control_dt/c.integration_dt)):
            self.vehicle_state = integrate(self.vehicle_state,control,c.integration_dt,c.wheelbase)
            executed_substeps += 1
            self.integration_steps += 1
            self.sim_time = self.integration_steps*c.integration_dt
            reason,geometry = assess_state(self.vehicle_state,self.scene,c)
            self.min_clearance = min(self.min_clearance,geometry['obstacle_clearance_m'])
            v,delta = self.vehicle_state[3:]
            violation = max(c.v_min-v,v-c.v_max,abs(delta)-c.steering_max,0.)
            self.max_violation = max(self.max_violation,float(violation))
            self.max_speed_violation=max(self.max_speed_violation,float(max(c.v_min-v,v-c.v_max,0.)))
            self.max_steering_violation=max(self.max_steering_violation,float(max(abs(delta)-c.steering_max,0.)))
            if reason:
                break
        elapsed = executed_substeps*c.integration_dt
        self.control_steps += 1
        distance,angle = self._errors()
        within_goal = (reason is None and self.scene.target.covers(footprint(self.vehicle_state,c))
                       and distance<=c.position_tolerance and abs(angle)<=c.heading_tolerance
                       and abs(self.vehicle_state[3])<=c.speed_tolerance
                       and abs(self.vehicle_state[4])<=c.steering_tolerance)
        self.hold_count = self.hold_count+1 if within_goal else 0
        if reason is None and self.hold_count>=c.hold_steps:
            reason = 'success'
        self._done = reason is not None
        scale = np.array([c.acceleration_max,c.omega_max])
        terms = {'shaping':10*(c.gamma*(0. if self._done else self._potential())-before),
                 'time':self._time_penalty(start_time,self.sim_time),
                 'effort':-.02*float(np.sum((control/scale)**2))*elapsed,
                 'smoothness':-.02*float(np.sum(((control-self.previous_control)/scale)**2)),
                 'terminal':100. if reason=='success' else (-100. if reason else 0.)}
        reward = float(sum(terms.values()))
        self.previous_control = control
        self.episode_return += reward
        self.trajectory.append(self.vehicle_state[:2].copy())
        self.last_info = self._info(reason,geometry,control,terms,reward)
        if self._done and self.render_mode=='human' and not self._viewer_closed:
            self._pending_terminal_frame=display_frame(self.vehicle_state,self.scene,c,self.last_info,self.trajectory)
        return self._observation(),reward,self._done,False,self.last_info.copy()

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
