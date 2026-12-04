"""SAC/PPO training entry points."""
from collections import Counter, deque
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import subprocess
import time
import numpy as np
import torch
from stable_baselines3 import SAC, PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from .config import EnvConfig, TASK_ID, load_config
from .env import ParkingEnv
from .evaluation import evaluate_model, make_initial_states
from .provenance import file_sha256, save_checkpoint


def _settings(algorithm,config):
    common={'gamma':config.gamma,'learning_rate':3e-4,'policy_kwargs':{
        'features_extractor_kwargs':{'cnn_output_dim':128},
        'net_arch':[128,128]}}
    if algorithm=='sac':
        return {**common,'batch_size':128,'buffer_size':50000,
                'learning_starts':5000,'train_freq':1,'gradient_steps':1,'ent_coef':'auto'}
    if algorithm=='ppo':
        return {**common,'n_steps':1024,'batch_size':128,
                'n_epochs':10,'gae_lambda':.95,'clip_range':.2,'ent_coef':.01}
    raise ValueError('Algorithm must be sac or ppo')


def build_model(algorithm,env,seed=0,device='auto'):
    torch.set_num_threads(2)
    settings=_settings(algorithm,env.unwrapped.config)
    return {'sac':SAC,'ppo':PPO}[algorithm]('MultiInputPolicy',env,seed=seed,device=device,verbose=0,**settings)


class RunCallback(BaseCallback):
    def __init__(self,directory,config,render=False):
        super().__init__()
        self.directory,self.config,self.render=directory,config,render
        self.best=-1.
        self.recent_episodes=deque(maxlen=100)
        self.completed_episodes=0
        self.progress_started=None
        self.last_info=None

    def _on_training_start(self):
        self.initial_steps=self.model.num_timesteps
        self.requested_steps=self.locals['total_timesteps']-self.initial_steps
        self.progress_started=time.perf_counter()
        print(f'TRAIN START | algorithm={type(self.model).__name__.upper()} | device={self.model.device}'
              f' | seed={self.model.seed} | task={TASK_ID} | initial_steps={self.initial_steps}'
              f' | requested_steps={self.requested_steps}',flush=True)
        self.report_progress()

    def report_progress(self,status=None):
        if self.progress_started is None:
            return
        total_steps=self.model.num_timesteps
        completed=max(0,total_steps-self.initial_steps)
        fraction=min(completed/max(self.requested_steps,1),1.)
        filled=int(20*fraction)
        bar='#'*filled+'-'*(20-filled)
        elapsed=max(0.,time.perf_counter()-self.progress_started)
        speed=completed/elapsed if elapsed else 0.
        eta=f'{max(0,self.requested_steps-completed)/speed:.1f}s' if speed else 'n/a'
        label=f'TRAIN {status.upper()}' if status else 'TRAIN PROGRESS'
        print(f'{label} [{bar}] {fraction:.1%} | steps={completed}/{self.requested_steps}'
              f' | total_steps={total_steps} | elapsed={elapsed:.1f}s'
              f' | ETA={eta} | speed={speed:.1f} step/s | episodes={self.completed_episodes}',flush=True)
        if self.last_info is not None and 'vehicle_state' in self.last_info:
            info=self.last_info
            print(f'TRAIN STATE | episode_sim_time={info["sim_time"]:.2f}s'
                  f' | v={info["vehicle_state"][3]:.3f}m/s'
                  f' | position_error={info["position_error_m"]:.3f}m'
                  f' | reason={info.get("termination_reason") or "running"}',flush=True)
        count=len(self.recent_episodes)
        if not count:
            print('TRAIN STATS | recent_episodes=0 | return_mean=n/a | success=n/a'
                  ' | waiting for completed episodes',flush=True)
            return
        reasons=Counter(row['termination_reason'] for row in self.recent_episodes)
        mean=lambda key:float(np.mean([row[key] for row in self.recent_episodes]))
        out_of_bounds=reasons['scene_out_of_bounds']+reasons['road_out_of_bounds']
        print(f'TRAIN STATS | recent_episodes={count} | return_mean={mean("episode_return"):.3f}'
              f' | success={reasons["success"]/count:.1%} | collision={reasons["collision"]/count:.1%}'
              f' | out_of_bounds={out_of_bounds/count:.1%}'
              f' | duration_mean={mean("sim_time"):.2f}s'
              f' | position_error_mean={mean("position_error_m"):.3f}m'
              f' | heading_error_mean={np.degrees(mean("heading_error_rad")):.2f}deg',flush=True)

    def save(self,name):
        return save_checkpoint(self.model,self.directory/name,self.config,self.best)

    def _on_step(self):
        for info in self.locals.get('infos',[]):
            self.last_info=info
            if info.get('termination_reason'):
                row={key:info.get(key) for key in ('termination_reason','sim_time','episode_return',
                                                  'position_error_m','heading_error_rad','max_state_violation',
                                                  'world_violation_m','max_speed_violation_mps','max_steering_violation_rad',
                                                  'collision','scene_out_of_bounds','road_out_of_bounds')}
                row['environment_steps']=self.num_timesteps
                self.completed_episodes+=1
                self.recent_episodes.append(row)
                with (self.directory/'episodes.jsonl').open('a',encoding='utf-8') as handle:
                    handle.write(json.dumps(row)+'\n')
        if self.render:
            self.training_env.env_method('render')
        if self.num_timesteps%1000==0:
            self.report_progress()
        if self.num_timesteps%10000==0:
            print(f'VALIDATION START | total_steps={self.num_timesteps} | episodes=20 | episode_time_limit=none',flush=True)
            checkpoint_name=f'checkpoint_{self.num_timesteps:09}'
            checkpoint=self.save(checkpoint_name)
            validation_states=make_initial_states(self.config,20,10000)
            summary=evaluate_model(self.model,self.config,self.directory/'validation'/str(self.num_timesteps),
                                   initial_states=validation_states,
                                   model_reference={'checkpoint':checkpoint_name+'.zip',
                                                    'checkpoint_sha256':checkpoint['checkpoint_sha256']})
            print(f'VALIDATION RESULT | total_steps={self.num_timesteps}'
                  f' | success={summary["success_rate"]:.1%}'
                  f' | max_state_violation={summary["max_state_violation"]:.3g}',flush=True)
            improved=summary['success_rate']>self.best
            if improved:
                self.best=summary['success_rate']
                self.save('best')
            self.save('latest')
            (self.directory/'progress.json').write_text(json.dumps({'environment_steps':self.num_timesteps,
                'task_id':TASK_ID,'best_validation_success_rate':self.best,'latest_validation':summary},indent=2),encoding='utf-8')
        return True


def train_run(algorithm,output,steps=300000,seed=0,config=None,render=False,device='auto',resume=None):
    resume_manifest=None
    checkpoint_state=None
    if resume is not None:
        resume=Path(resume)
        if not resume.is_file():
            raise FileNotFoundError(resume)
        resume_manifest=json.loads((resume.parent/'manifest.json').read_text(encoding='utf-8'))
        checkpoint_state=json.loads(resume.with_suffix('.state.json').read_text(encoding='utf-8'))
        if resume_manifest.get('task_id')!=TASK_ID or checkpoint_state.get('task_id')!=TASK_ID:
            raise ValueError('Checkpoint task definition differs from the current task; start a new training run')
        saved_config=load_config(resume.parent/'config.json')
        if checkpoint_state['checkpoint_sha256']!=file_sha256(resume):
            raise ValueError('Checkpoint hash does not match its state metadata')
        if resume_manifest['algorithm']!=algorithm:
            raise ValueError('Checkpoint algorithm does not match requested training')
        if config is None:
            config=saved_config
        if config.to_dict()!=saved_config.to_dict():
            raise ValueError('Checkpoint environment configuration does not match')
    config=config or EnvConfig()
    settings=_settings(algorithm,config)
    if steps<1:
        raise ValueError('Training steps must be positive')
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    (output/'config.json').write_text(json.dumps(config.to_dict(),indent=2),encoding='utf-8')
    root=Path(__file__).resolve().parents[2]
    commit=subprocess.run(['git','rev-parse','HEAD'],cwd=root,capture_output=True,text=True)
    dirty=subprocess.run(['git','status','--porcelain'],cwd=root,capture_output=True,text=True)
    manifest={'task_id':TASK_ID,'algorithm':algorithm,'seed':seed,'requested_steps':steps,'hyperparameters':settings,
              'started_utc':datetime.now(timezone.utc).isoformat(),'git_commit':commit.stdout.strip(),
              'source_dirty':bool(dirty.stdout.strip()),'status':'running','episode_time_limit':None,
              'versions':{name:importlib.metadata.version(name) for name in ['torch','numpy','gymnasium','stable-baselines3','shapely','pillow','opencv-python']}}
    env=ParkingEnv(config,render_mode='human' if render else None)
    env.mode_label='train'
    wrapped=Monitor(env,str(output/'monitor.csv'))
    started=time.perf_counter()
    model=None
    callback=RunCallback(output,config,render)
    if checkpoint_state is not None:
        callback.best=checkpoint_state['best_validation_success_rate']
    try:
        if resume is None:
            model=build_model(algorithm,wrapped,seed=seed,device=device)
        else:
            torch.set_num_threads(2)
            model={'sac':SAC,'ppo':PPO}[algorithm].load(resume,env=wrapped,device=device)
            model.set_random_seed(seed)
            manifest['hyperparameters']=resume_manifest['hyperparameters']
            manifest['resumed_from_checkpoint']=resume.name
            manifest['resume_reference']={'run':resume.parent.name,
                'checkpoint':resume.name,'checkpoint_sha256':checkpoint_state['checkpoint_sha256'],
                'source_git_commit':resume_manifest.get('git_commit'),
                'best_validation_success_rate':callback.best}
            manifest['replay_restored']=False
            if algorithm=='sac':
                model.learning_starts=model.num_timesteps+int(manifest['hyperparameters']['learning_starts'])
                manifest['replay_rewarmup_until_environment_step']=model.learning_starts
        initial_steps=model.num_timesteps
        manifest['initial_environment_steps']=initial_steps
        manifest['device']=str(model.device)
        (output/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        model.learn(total_timesteps=steps,callback=callback,reset_num_timesteps=False)
        manifest['status']='finished'
    except KeyboardInterrupt:
        manifest['status']='interrupted'
    except Exception as error:
        manifest['status']='failed'
        manifest['error']=str(error)
        raise
    finally:
        if model is not None:
            save_checkpoint(model,output/'model',config,callback.best)
            manifest['actual_environment_steps']=model.num_timesteps
            manifest['additional_environment_steps']=model.num_timesteps-manifest.get('initial_environment_steps',0)
        if hasattr(env,'vehicle_state') and not env._done:
            manifest['unfinished_episode']={'sim_time':env.sim_time,
                'integration_steps':env.integration_steps,'vehicle_state':env.vehicle_state.tolist(),
                'episode_return':env.episode_return}
        manifest['elapsed_seconds']=time.perf_counter()-started
        manifest['best_validation_success_rate']=callback.best
        (output/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        callback.report_progress(manifest['status'])
        wrapped.close()
    return manifest
