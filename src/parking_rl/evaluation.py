"""Independent, deterministic policy evaluation."""
from collections import Counter
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image
from .env import ParkingEnv
from .provenance import policy_sha256


def make_initial_states(config,stage='C',episodes=100,seed_base=20000):
    env = ParkingEnv(config)
    states = []
    for i in range(episodes):
        opts = {'stage':stage}
        if stage=='C':
            opts['side'] = 'right' if i%2==0 else 'left'
        _,info = env.reset(seed=seed_base+i,options=opts)
        states.append(info['vehicle_state'].tolist())
    env.close()
    return states


def evaluate_model(model,config,output,initial_states=None,stage='C',episodes=100,model_reference=None):
    output = Path(output)
    output.mkdir(parents=True,exist_ok=False)
    states = initial_states if initial_states is not None else make_initial_states(config,stage,episodes)
    if len(states)==0:
        raise ValueError('Evaluation requires at least one initial state')
    (output/'initial_states.json').write_text(json.dumps(states,indent=2),encoding='utf-8')
    provenance={'kind':'deterministic_evaluation','created_utc':datetime.now(timezone.utc).isoformat(),
                'algorithm_class':type(model).__name__,'policy_sha256':policy_sha256(model),
                'model_environment_steps':model.num_timesteps,'effective_config':config.to_dict(),
                'stage':stage,'model_reference':model_reference or {'kind':'in_memory_model'}}
    (output/'manifest.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    env = ParkingEnv(config,render_mode='rgb_array')
    env.mode_label = 'eval'
    results=[]
    prediction_seconds=0.
    predictions=0
    flags=['collision','scene_out_of_bounds','road_out_of_bounds']
    reward_fields=['shaping','time','effort','smoothness','terminal']
    fields=['step','time','x','y','theta','v','delta','q_a','q_omega','a','omega','reward','reason',
            'world_violation_m','speed_violation_mps','steering_violation_rad',*flags,
            *['reward_'+key for key in reward_fields]]
    try:
        for i,state in enumerate(states):
            obs,info=env.reset(options={'state':state,'stage':stage})
            if i==0:
                Image.fromarray(env.render()).save(output/'first_initial.png')
            total_variation=0.
            previous=np.zeros(2)
            with (output/f'trajectory_{i:03}.csv').open('w',encoding='utf-8',newline='') as handle:
                writer=csv.writer(handle)
                writer.writerow(fields)
                writer.writerow([0,0,*state,0,0,0,0,0,'',0,0,0,False,False,False,0,0,0,0,0])
                done=False
                step=0
                while not done:
                    started=time.perf_counter()
                    action,_=model.predict(obs,deterministic=True)
                    prediction_seconds+=time.perf_counter()-started
                    predictions+=1
                    obs,reward,terminated,truncated,info=env.step(action)
                    done=terminated or truncated
                    step+=1
                    control=info['physical_action']
                    total_variation+=float(np.sum(np.abs(control-previous)))
                    previous=control
                    writer.writerow([step,info['sim_time'],*info['vehicle_state'],*action,*control,reward,info['termination_reason'] or '',
                                     info['world_violation_m'],info['max_speed_violation_mps'],info['max_steering_violation_rad'],
                                     *[info[key] for key in flags],*[info['reward_terms'][key] for key in reward_fields]])
            results.append({'episode':i,'initial_state':list(state),'is_success':info['is_success'],
                            'reason':info['termination_reason'],'sim_time':info['sim_time'],
                            'return':info['episode_return'],'position_error_m':info['position_error_m'],
                            'heading_error_rad':info['heading_error_rad'],
                            'min_obstacle_clearance_m':info['min_obstacle_clearance_m'],
                            'max_state_violation':info['max_state_violation'],
                            'world_violation_m':info['world_violation_m'],
                            'max_speed_violation_mps':info['max_speed_violation_mps'],
                            'max_steering_violation_rad':info['max_steering_violation_rad'],
                            **{key:info[key] for key in flags},
                            'control_total_variation':total_variation})
            if i==0:
                Image.fromarray(env.render()).save(output/'first_final.png')
        counts=dict(Counter(r['reason'] for r in results))
        summary={'episodes':len(results),'stage':stage,'success_rate':sum(r['is_success'] for r in results)/len(results),
                 'termination_counts':counts,'mean_position_error_m':float(np.mean([r['position_error_m'] for r in results])),
                 'max_state_violation':max(r['max_state_violation'] for r in results),
                 'max_world_violation_m':max(r['world_violation_m'] for r in results),
                 'max_speed_violation_mps':max(r['max_speed_violation_mps'] for r in results),
                 'max_steering_violation_rad':max(r['max_steering_violation_rad'] for r in results),
                 'mean_prediction_ms':1000*prediction_seconds/max(predictions,1)}
        (output/'episodes.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
        (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        return summary
    finally:
        env.close()
