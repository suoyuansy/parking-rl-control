"""Independent, deterministic policy evaluation."""
from collections import Counter
import csv
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image
from .env import ParkingEnv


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


def evaluate_model(model,config,output,initial_states=None,stage='C',episodes=100):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Evaluation directory is not empty: {output}')
    output.mkdir(parents=True,exist_ok=True)
    states = initial_states if initial_states is not None else make_initial_states(config,stage,episodes)
    if len(states)==0:
        raise ValueError('Evaluation requires at least one initial state')
    (output/'initial_states.json').write_text(json.dumps(states,indent=2),encoding='utf-8')
    env = ParkingEnv(config,render_mode='rgb_array')
    env.mode_label = 'eval'
    results=[]
    prediction_seconds=0.
    predictions=0
    fields=['step','time','x','y','theta','v','delta','q_a','q_omega','a','omega','reward','reason']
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
                writer.writerow([0,0,*state,0,0,0,0,0,''])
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
                    writer.writerow([step,info['sim_time'],*info['vehicle_state'],*action,*control,reward,info['termination_reason'] or ''])
            results.append({'episode':i,'initial_state':list(state),'is_success':info['is_success'],
                            'reason':info['termination_reason'],'sim_time':info['sim_time'],
                            'return':info['episode_return'],'position_error_m':info['position_error_m'],
                            'heading_error_rad':info['heading_error_rad'],
                            'min_obstacle_clearance_m':info['min_obstacle_clearance_m'],
                            'max_state_violation':info['max_state_violation'],
                            'control_total_variation':total_variation})
            if i==0:
                Image.fromarray(env.render()).save(output/'first_final.png')
        counts=dict(Counter(r['reason'] for r in results))
        summary={'episodes':len(results),'stage':stage,'success_rate':sum(r['is_success'] for r in results)/len(results),
                 'termination_counts':counts,'mean_position_error_m':float(np.mean([r['position_error_m'] for r in results])),
                 'max_state_violation':max(r['max_state_violation'] for r in results),
                 'mean_prediction_ms':1000*prediction_seconds/max(predictions,1)}
        (output/'episodes.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
        (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        return summary
    finally:
        env.close()
