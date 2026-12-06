"""Independent, deterministic policy evaluation."""
from collections import Counter
from copy import deepcopy
from dataclasses import replace
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image
from .env import ParkingEnv
from .provenance import policy_sha256
from .config import TASK_ID, LIDAR_RAYS, OBSERVATION_SCHEMA, START_SAMPLING
from .rewards import REWARD_TERMS


def make_scenarios(config,episodes=100,seed_base=20000):
    """Generate a repeatable held-out set containing both geometry and initial pose."""
    if episodes<1:
        raise ValueError('Evaluation requires at least one scenario')
    env=ParkingEnv(config)
    cases=[]
    try:
        for i in range(episodes):
            env.reset(seed=seed_base+i)
            cases.append(env.scenario_snapshot())
    finally:
        env.close()
    return cases


def make_initial_states(config,episodes=100,seed_base=20000):
    """Utility for explicit-state tests on the configured fixed scene."""
    return [case['initial_state'] for case in make_scenarios(replace(config,randomize_layout=False),episodes,seed_base)]


def evaluate_model(model,config,output,initial_states=None,episodes=100,model_reference=None,scenarios=None):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    if initial_states is not None and scenarios is not None:
        raise ValueError('Use either scenarios or explicit fixed-scene initial_states')
    if initial_states is not None:
        cases=[]
        builder=ParkingEnv(config)
        try:
            for state in initial_states:
                builder.reset(options={'state':state})
                cases.append(builder.scenario_snapshot())
        finally:
            builder.close()
    else:
        cases=scenarios if scenarios is not None else make_scenarios(config,episodes)
    if len(cases)==0:
        raise ValueError('Evaluation requires at least one scenario')
    states=[case['initial_state'] for case in cases]
    (output/'scenarios.json').write_text(json.dumps(cases,indent=2),encoding='utf-8')
    (output/'initial_states.json').write_text(json.dumps(states,indent=2),encoding='utf-8')
    provenance={'task_id':TASK_ID,'kind':'deterministic_evaluation','created_utc':datetime.now(timezone.utc).isoformat(),
                'observation_schema':OBSERVATION_SCHEMA,
                'initial_state_sampling':({'name':'explicit_states'} if initial_states is not None else
                                          {'name':'replayed_scenarios'} if scenarios is not None else deepcopy(START_SAMPLING)),
                'algorithm_class':type(model).__name__,'policy_sha256':policy_sha256(model),
                'model_environment_steps':model.num_timesteps,'effective_config':config.to_dict(),
                'model_reference':model_reference or {'kind':'in_memory_model'},
                'status':'running','scenario_source':'explicit_states' if initial_states is not None else ('replayed_scenarios' if scenarios is not None else 'heldout_seed_20000_plus_index'),
                'unique_layouts':len({case['layout_id'] for case in cases}),
                'episode_step_limit':config.max_episode_steps,
                'episode_time_limit':config.max_episode_steps*config.control_dt,'requested_episodes':len(states)}
    (output/'manifest.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    env = ParkingEnv(config,render_mode='rgb_array')
    env.mode_label = 'eval'
    results=[]
    active_episode=None
    prediction_seconds=0.
    predictions=0
    flags=['collision','scene_out_of_bounds']
    reward_fields=REWARD_TERMS
    fields=['step','time','x','y','theta','v','delta','q_a','q_omega','a','omega','reward','reason',
            'world_violation_m','speed_violation_mps','steering_violation_rad',*flags,'terminated','truncated',
            'last_motion_direction','direction_changed','direction_change_count',
            *['reward_'+key for key in reward_fields],'layout_id',*['lidar_'+str(i)+'_m' for i in range(LIDAR_RAYS)]]
    print(f'EVAL START | episodes={len(states)} | episode_step_limit={config.max_episode_steps}'
          f' | episode_time_limit={config.max_episode_steps*config.control_dt:g}s | Ctrl+C interrupts evaluation',flush=True)
    try:
        for i,(state,case) in enumerate(zip(states,cases)):
            obs,info=env.reset(options={'scenario':case})
            active_episode=i
            if i==0:
                Image.fromarray(env.render()).save(output/'first_initial.png')
            total_variation=0.
            previous=np.zeros(2)
            with (output/f'trajectory_{i:03}.csv').open('w',encoding='utf-8',newline='') as handle:
                writer=csv.DictWriter(handle,fieldnames=fields)
                writer.writeheader()
                initial={key:0 for key in fields}
                initial.update(dict(zip(['x','y','theta','v','delta'],state)))
                initial.update({'reason':'','terminated':False,'truncated':False,'layout_id':case['layout_id'],
                                'last_motion_direction':info['last_motion_direction'],'direction_changed':False,
                                **{key:False for key in flags},
                                **{'lidar_'+str(k)+'_m':v for k,v in enumerate(info['lidar_distances_m'])}})
                writer.writerow(initial)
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
                    row=dict(zip(['x','y','theta','v','delta'],info['vehicle_state']))
                    row.update(dict(zip(['q_a','q_omega'],action)))
                    row.update(dict(zip(['a','omega'],control)))
                    row.update({'step':step,'time':info['sim_time'],'reward':reward,
                                'reason':info['termination_reason'] or '',
                                'world_violation_m':info['world_violation_m'],
                                'speed_violation_mps':info['max_speed_violation_mps'],
                                'steering_violation_rad':info['max_steering_violation_rad'],
                                **{key:info[key] for key in flags},'terminated':terminated,'truncated':truncated,
                                **{key:info[key] for key in ['last_motion_direction','direction_changed','direction_change_count']},
                                **{'reward_'+key:info['reward_terms'][key] for key in reward_fields},
                                'layout_id':info['layout_id'],
                                **{'lidar_'+str(k)+'_m':v for k,v in enumerate(info['lidar_distances_m'])}})
                    writer.writerow(row)
                    if step%1000==0:
                        handle.flush()
                        print(f'EVAL PROGRESS | episode={i+1}/{len(states)} | steps={step}'
                              f' | sim_time={info["sim_time"]:.2f}s | v={info["vehicle_state"][3]:.3f}m/s'
                              f' | position_error={info["position_error_m"]:.3f}m',flush=True)
            results.append({'episode':i,'layout_id':case['layout_id'],'initial_state':list(state),'is_success':info['is_success'],
                            'control_steps':info['control_steps'],'terminated':terminated,'truncated':truncated,
                            'reason':info['termination_reason'],'sim_time':info['sim_time'],
                            'return':info['episode_return'],'position_error_m':info['position_error_m'],
                            'heading_error_rad':info['heading_error_rad'],
                            'min_obstacle_clearance_m':info['min_obstacle_clearance_m'],
                            'max_state_violation':info['max_state_violation'],
                            'world_violation_m':info['world_violation_m'],
                            'max_speed_violation_mps':info['max_speed_violation_mps'],
                            'max_steering_violation_rad':info['max_steering_violation_rad'],
                            **{key:info[key] for key in flags},
                            'control_total_variation':total_variation,'direction_change_count':info['direction_change_count']})
            active_episode=None
            print(f'EVAL EPISODE | episode={i+1}/{len(states)} | reason={info["termination_reason"]}'
                  f' | sim_time={info["sim_time"]:.2f}s',flush=True)
            if i==0:
                Image.fromarray(env.render()).save(output/'first_final.png')
        counts=dict(Counter(r['reason'] for r in results))
        summary={'task_id':TASK_ID,'episodes':len(results),'success_rate':sum(r['is_success'] for r in results)/len(results),
                 'termination_counts':counts,'mean_position_error_m':float(np.mean([r['position_error_m'] for r in results])),
                 'max_state_violation':max(r['max_state_violation'] for r in results),
                 'max_world_violation_m':max(r['world_violation_m'] for r in results),
                 'max_speed_violation_mps':max(r['max_speed_violation_mps'] for r in results),
                 'max_steering_violation_rad':max(r['max_steering_violation_rad'] for r in results),
                 'mean_prediction_ms':1000*prediction_seconds/max(predictions,1)}
        (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        provenance['status']='finished'
        return summary
    except KeyboardInterrupt:
        provenance['status']='interrupted'
        print(f'EVAL INTERRUPTED | completed_episodes={len(results)}/{len(states)} | partial results saved',flush=True)
        raise
    except Exception as error:
        provenance['status']='failed'
        provenance['error']=str(error)
        raise
    finally:
        provenance['completed_episodes']=len(results)
        if active_episode is not None:
            provenance['unfinished_episode']={'episode':active_episode,'sim_time':env.sim_time,
                'control_steps':env.control_steps,'vehicle_state':env.vehicle_state.tolist(),
                'episode_return':env.episode_return,'scenario':env.scenario_snapshot(),
                'last_motion_direction':env.last_motion_direction,'direction_change_count':env.direction_change_count}
        (output/'episodes.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
        (output/'manifest.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
        env.close()
