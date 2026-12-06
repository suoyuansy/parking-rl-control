from pathlib import Path
import json
import shutil
import subprocess
import sys
from dataclasses import replace
import numpy as np
import pytest
import torch
from parking_rl.config import EnvConfig, TASK_ID
import parking_rl.training as training
from parking_rl.env import ParkingEnv
from parking_rl.training import build_model, train_run, RunCallback
from parking_rl.evaluation import evaluate_model, make_initial_states


@pytest.fixture(autouse=True)
def small_training_settings(monkeypatch):
    """Bound test runtime without exposing a reduced-training mode to users."""
    original_settings=training._settings
    def settings(algorithm,config):
        values=original_settings(algorithm,config)
        values['policy_kwargs']={'net_arch':[32]}
        values['batch_size']=8
        if algorithm=='sac':
            # Production 32/8 scheduling has its own real-learning tests.
            values.update(buffer_size=256,learning_starts=8,train_freq=1,gradient_steps=1)
        else:
            values.update(n_steps=8,n_epochs=1)
        return values
    monkeypatch.setattr(training,'_settings',settings)


def test_cli_only_exposes_check_train_and_evaluate():
    result=subprocess.run([sys.executable,'-m','parking_rl','--help'],capture_output=True,text=True)
    assert result.returncode==0
    assert '{check-env,train,evaluate}' in result.stdout


@pytest.mark.parametrize('removed_args',[
    ['demo','--steps','0'],
    ['train','--algorithm','sac','--steps','1','--smoke'],
    ['train','--algorithm','sac','--steps','1','--stage','A'],
])
def test_cli_rejects_removed_commands_and_options(removed_args,tmp_path):
    if removed_args[0]=='train':
        removed_args=[*removed_args,'--output',str(tmp_path/'run')]
    result=subprocess.run([sys.executable,'-m','parking_rl',*removed_args],capture_output=True,text=True,timeout=30)
    assert result.returncode==2


@pytest.mark.parametrize('algorithm',['sac','ppo'])
@pytest.mark.parametrize('training_device',[
    'cpu',
    pytest.param('cuda',marks=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA is not available')),
])
def test_short_learning_save_reload_preserves_deterministic_action(tmp_path,algorithm,training_device):
    env = ParkingEnv()
    try:
        model = build_model(algorithm,env,seed=3,device=training_device)
        model.learn(16)
        obs,_ = env.reset(seed=77)
        expected_weights = {name:value.detach().cpu().clone() for name,value in model.policy.state_dict().items()}
        model.save(tmp_path/'model')
        restored = type(model).load(tmp_path/'model.zip',device='cpu')
        restored_weights = restored.policy.state_dict()
        assert restored_weights.keys() == expected_weights.keys()
        for name,expected in expected_weights.items():
            assert torch.equal(expected,restored_weights[name].detach().cpu()),name

        # Compare inference on the same device: CPU/CUDA kernels may round differently.
        # Moving the original policy after saving also checks CUDA checkpoints on CPU.
        model.policy.to(restored.device)
        before = model.predict(obs,deterministic=True)[0]
        np.testing.assert_allclose(before,restored.predict(obs,deterministic=True)[0],atol=1e-6)
    finally:
        env.close()


def test_training_run_refuses_to_overwrite_and_records_real_metrics(tmp_path):
    output=tmp_path/'run'
    train_run('ppo',output,steps=16,seed=1)
    assert (output/'model.zip').is_file()
    assert (output/'config.json').is_file()
    assert (output/'manifest.json').is_file()
    with pytest.raises(FileExistsError):
        train_run('ppo',output,steps=16,seed=1)


def test_evaluation_uses_explicit_initial_states_and_saves_each_episode(tmp_path):
    env=ParkingEnv()
    model=build_model('ppo',env,seed=0)
    initial=[[0,-1.4,np.pi/2,0,0]]
    output=tmp_path/'evaluation'
    result=evaluate_model(model,EnvConfig(),output,initial_states=initial)
    assert result['episodes']==1
    assert sum(result['termination_counts'].values())==1
    assert (output/'episodes.json').is_file()
    assert (output/'trajectory_000.csv').is_file()


def test_resume_keeps_weights_and_counts_additional_steps(tmp_path,capsys):
    first=tmp_path/'first'
    second=tmp_path/'second'
    train_run('ppo',first,steps=16,seed=1)
    capsys.readouterr()
    result=train_run('ppo',second,steps=8,seed=1,resume=first/'model.zip')
    assert result['initial_environment_steps']==16
    assert result['additional_environment_steps']==8
    assert result['actual_environment_steps']==24
    output=capsys.readouterr().out
    assert 'steps=0/8' in output
    assert 'steps=8/8' in output
    assert 'total_steps=24' in output


def _completed_episode(reason,episode_return,position_error):
    return {'termination_reason':reason,'sim_time':.2,'episode_return':episode_return,
            'position_error_m':position_error,'heading_error_rad':0.,'max_state_violation':0.,
            'world_violation_m':0.,'max_speed_violation_mps':0.,'max_steering_violation_rad':0.,
            'collision':reason=='collision','scene_out_of_bounds':reason=='scene_out_of_bounds',
            'road_out_of_bounds':reason=='road_out_of_bounds'}


def test_progress_reports_training_statistics_at_1000_steps_not_each_episode(tmp_path,capsys):
    env=ParkingEnv()
    try:
        model=build_model('ppo',env,device='cpu')
        callback=RunCallback(tmp_path,EnvConfig())
        callback.init_callback(model)
        callback.on_training_start({'total_timesteps':1024,'infos':[]},{})
        startup=capsys.readouterr().out
        assert 'TRAIN START' in startup and 'steps=0/1024' in startup
        assert 'recent_episodes=0' in startup and 'return_mean=n/a' in startup

        model.num_timesteps=999
        callback.locals['infos']=[_completed_episode('success',100.,.1)]
        callback.on_step()
        assert capsys.readouterr().out==''

        model.num_timesteps=1000
        callback.locals['infos']=[_completed_episode('collision',-100.,.5)]
        callback.on_step()
        output=capsys.readouterr().out
        assert '97.7%' in output and 'steps=1000/1024' in output
        assert 'episodes=2' in output and 'recent_episodes=2' in output
        assert 'return_mean=0.000' in output
        assert 'success=50.0%' in output and 'collision=50.0%' in output
        assert 'timeout=' not in output
        assert 'position_error_mean=0.300m' in output
    finally:
        env.close()


def test_progress_uses_last_100_completed_episodes_and_preserves_partial_progress(tmp_path,capsys):
    env=ParkingEnv()
    try:
        model=build_model('ppo',env,device='cpu')
        callback=RunCallback(tmp_path,EnvConfig())
        callback.init_callback(model)
        callback.on_training_start({'total_timesteps':200,'infos':[]},{})
        capsys.readouterr()
        for step in range(1,102):
            model.num_timesteps=step
            callback.locals['infos']=[_completed_episode('success',100.,.1) if step==1
                                     else _completed_episode('collision',-100.,.5)]
            callback.on_step()
        callback.report_progress('interrupted')
        output=capsys.readouterr().out
        assert 'TRAIN INTERRUPTED' in output
        assert '50.5%' in output and 'steps=101/200' in output
        assert 'episodes=101' in output and 'recent_episodes=100' in output
        assert 'return_mean=-100.000' in output
        assert 'success=0.0%' in output and 'collision=100.0%' in output
    finally:
        env.close()


@pytest.mark.parametrize('algorithm,requested_steps',[('sac',16),('ppo',9)])
def test_global_training_budget_preserves_an_unfinished_episode(tmp_path,capsys,monkeypatch,algorithm,requested_steps):
    original_reset=ParkingEnv.reset
    def reset_at_safe_start(self,*,seed=None,options=None):
        return original_reset(self,seed=seed,options={'state':[0,3.0,np.pi/2,0,0]})
    monkeypatch.setattr(ParkingEnv,'reset',reset_at_safe_start)
    # Hold the car still to test budget accounting independently of exploration.
    original_step=ParkingEnv.step
    def idle_step(self,action):
        return original_step(self,np.zeros(2))
    monkeypatch.setattr(ParkingEnv,'step',idle_step)
    result=train_run(algorithm,tmp_path/'run',steps=requested_steps,
                     device='cpu')
    output=capsys.readouterr().out
    assert f'algorithm={algorithm.upper()}' in output
    assert 'TRAIN START' in output and 'TRAIN FINISHED' in output
    assert f'steps=0/{requested_steps}' in output and f'steps=16/{requested_steps}' in output
    assert result['actual_environment_steps']==16
    assert '100.0%' in output and '177.8%' not in output
    assert 'episodes=0' in output and 'recent_episodes=0' in output
    assert 'return_mean=n/a' in output and 'TRAIN STATE' in output
    assert 'timeout=' not in output
    assert result['unfinished_episode']['sim_time']==pytest.approx(1.6)
    assert len(result['unfinished_episode']['vehicle_state'])==5


@pytest.mark.parametrize('complete_first',[False,True])
def test_evaluation_preserves_partial_results_on_interrupt_before_the_step_limit(tmp_path,capsys,complete_first):
    class InterruptedPolicy:
        num_timesteps=0
        policy=torch.nn.Linear(1,1)
        calls=0
        def predict(self,obs,deterministic=True):
            self.calls+=1
            if self.calls>1050:
                raise KeyboardInterrupt
            return np.array([0.,0.]),None
    model=InterruptedPolicy()
    states=([[0,-1.4,np.pi/2,0,0]] if complete_first else [])+[[0,3.0,np.pi/2,0,0]]
    output=tmp_path/'evaluation'
    with pytest.raises(KeyboardInterrupt):
        evaluate_model(model,replace(EnvConfig(),max_episode_steps=2000),output,initial_states=states)
    assert model.calls==1051
    manifest=json.loads((output/'manifest.json').read_text())
    assert manifest['status']=='interrupted'
    assert manifest['episode_time_limit']==200. and manifest['episode_step_limit']==2000
    assert manifest['completed_episodes']==int(complete_first)
    assert manifest['unfinished_episode']['sim_time']>100
    assert manifest['unfinished_episode']['episode']==int(complete_first)
    assert len(json.loads((output/'episodes.json').read_text()))==int(complete_first)
    assert not (output/'summary.json').exists()
    assert 'EVAL PROGRESS' in capsys.readouterr().out


def test_evaluation_does_not_overwrite_partial_results(tmp_path):
    (tmp_path/'trajectory_000.csv').write_text('previous evidence',encoding='utf-8')
    model=build_model('ppo',ParkingEnv())
    with pytest.raises(FileExistsError):
        evaluate_model(model,EnvConfig(),tmp_path,initial_states=[[0,-1.4,np.pi/2,0,0]])


def test_evaluation_reserves_new_directory_even_when_existing_one_is_empty(tmp_path):
    model=build_model('ppo',ParkingEnv())
    with pytest.raises(FileExistsError):
        evaluate_model(model,EnvConfig(),tmp_path,initial_states=[[0,-1.4,np.pi/2,0,0]])


def test_evaluation_preserves_provenance_and_geometric_violation(tmp_path):
    output=tmp_path/'evaluation'
    model=build_model('ppo',ParkingEnv())
    summary=evaluate_model(model,EnvConfig(),output,initial_states=[[-9.145,4,0,-1,0]])
    rows=json.loads((output/'episodes.json').read_text())
    manifest=json.loads((output/'manifest.json').read_text())
    assert rows[0]['world_violation_m']>0
    assert rows[0]['scene_out_of_bounds']
    assert summary['max_world_violation_m']>0
    assert len(manifest['policy_sha256'])==64
    assert manifest['effective_config']['wheelbase']==2.6
    header=(output/'trajectory_000.csv').read_text().splitlines()[0]
    assert 'reward_shaping' in header and 'world_violation_m' in header


def test_resume_accepts_legacy_validation_metadata_without_creating_new_scores(tmp_path):
    first=tmp_path/'first'
    train_run('ppo',first,steps=16)
    shutil.copyfile(first/'model.zip',first/'selected.zip')
    shutil.copyfile(first/'model.state.json',first/'selected.state.json')
    checkpoint=json.loads((first/'selected.state.json').read_text())
    checkpoint['best_validation_success_rate']=.7
    (first/'selected.state.json').write_text(json.dumps(checkpoint))
    parent=json.loads((first/'manifest.json').read_text())
    parent['best_validation_success_rate']=.99
    (first/'manifest.json').write_text(json.dumps(parent))
    resumed=train_run('ppo',tmp_path/'resumed',steps=8,resume=first/'selected.zip')
    assert resumed['initial_environment_steps']==16
    assert resumed['resume_reference']['checkpoint_sha256']==checkpoint['checkpoint_sha256']
    assert resumed['evaluation_mode']=='manual'
    assert 'best_validation_success_rate' not in resumed
    restored=json.loads((tmp_path/'resumed'/'model.state.json').read_text())
    assert 'best_validation_success_rate' not in restored
    assert restored['task_id']==TASK_ID


def test_cli_evaluation_rejects_silent_physics_change(tmp_path):
    source=tmp_path/'run'
    train_run('ppo',source,steps=8)
    altered=tmp_path/'altered.json'
    altered.write_text(json.dumps(replace(EnvConfig(),wheelbase=2.8).to_dict()))
    result=subprocess.run([sys.executable,'-m','parking_rl','evaluate','--algorithm','ppo',
        '--model',str(source/'model.zip'),'--config',str(altered),'--episodes','1',
        '--output',str(tmp_path/'evaluation')],capture_output=True,text=True)
    assert result.returncode!=0
    assert 'config' in result.stderr.lower()


def test_cli_resume_keeps_checkpoint_physics_without_explicit_config(tmp_path):
    source=tmp_path/'run'
    train_run('ppo',source,steps=8,config=replace(EnvConfig(),wheelbase=2.8))
    output=tmp_path/'resumed'
    result=subprocess.run([sys.executable,'-m','parking_rl','train','--algorithm','ppo',
        '--resume',str(source/'model.zip'),'--steps','8',
        '--output',str(output)],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    assert json.loads((output/'config.json').read_text())['wheelbase']==2.8


@pytest.mark.parametrize('steps',[10000,20000])
def test_periodic_checkpoint_saves_without_running_validation(tmp_path,monkeypatch,capsys,steps):
    model=build_model('ppo',ParkingEnv())
    model.num_timesteps=steps
    callback=RunCallback(tmp_path,EnvConfig())
    callback.init_callback(model)
    callback.num_timesteps=steps
    callback.locals={'infos':[]}
    def unexpected_evaluation(*args,**kwargs):
        raise AssertionError('Training must not invoke synchronous evaluation')
    monkeypatch.setattr(training,'evaluate_model',unexpected_evaluation,raising=False)
    monkeypatch.setattr('parking_rl.evaluation.evaluate_model',unexpected_evaluation)
    callback._on_step()
    latest=json.loads((tmp_path/'latest.state.json').read_text())
    progress=json.loads((tmp_path/'progress.json').read_text())
    assert (tmp_path/f'checkpoint_{steps:09}.zip').is_file()
    assert latest['environment_steps']==steps and latest['task_id']==TASK_ID
    assert progress['environment_steps']==steps and progress['evaluation_mode']=='manual'
    assert 'latest_validation' not in progress
    assert 'best_validation_success_rate' not in latest
    assert not (tmp_path/'validation').exists() and not (tmp_path/'best.zip').exists()
    output=capsys.readouterr().out
    assert 'CHECKPOINT SAVED' in output
    assert 'VALIDATION START' not in output and 'EVAL START' not in output


def test_real_sac_collection_continues_past_the_former_validation_boundary(tmp_path,monkeypatch,capsys):
    original_settings=training._settings
    def collection_settings(algorithm,config):
        settings=original_settings(algorithm,config)
        settings['learning_starts']=10002
        return settings
    monkeypatch.setattr(training,'_settings',collection_settings)
    def unexpected_evaluation(*args,**kwargs):
        raise AssertionError('Training must continue collecting across 10000 steps')
    monkeypatch.setattr(training,'evaluate_model',unexpected_evaluation,raising=False)
    monkeypatch.setattr('parking_rl.evaluation.evaluate_model',unexpected_evaluation)
    result=train_run('sac',tmp_path/'run',steps=10001,device='cpu',
                     config=replace(EnvConfig()))
    assert result['status']=='finished' and result['actual_environment_steps']==10001
    assert result['evaluation_mode']=='manual'
    assert (tmp_path/'run'/'model.zip').is_file()
    assert (tmp_path/'run'/'checkpoint_000010000.zip').is_file()
    assert not (tmp_path/'run'/'validation').exists()
    output=capsys.readouterr().out
    assert 'TRAIN FINISHED' in output and 'VALIDATION START' not in output


def test_fixed_evaluation_initial_states_are_reproducible_on_the_configured_scene():
    first=np.asarray(make_initial_states(EnvConfig(),episodes=90))
    second=np.asarray(make_initial_states(EnvConfig(),episodes=90))
    np.testing.assert_array_equal(first,second)
    assert first.shape==(90,5)
    assert np.min(first[:,0])<-3 and np.max(first[:,0])>3
    env=ParkingEnv()
    for state in first:
        env.reset(options={'state':state})


@pytest.mark.parametrize('old_task_id',[None,'vertical-unlimited-v2','vertical-fixedstep-v3','vertical-feasible-v4','vertical-stepcap-v5','static-lidar-v6','bidirectional-lidar-v7','bidirectional-reversal-v8'])
def test_legacy_task_checkpoint_is_rejected_before_creating_output(tmp_path,old_task_id):
    source=tmp_path/'source'
    train_run('ppo',source,steps=8)
    manifest=json.loads((source/'manifest.json').read_text())
    if old_task_id is None:
        manifest.pop('task_id')
    else:
        manifest['task_id']=old_task_id
    (source/'manifest.json').write_text(json.dumps(manifest))
    output=tmp_path/'resumed'
    with pytest.raises(ValueError,match='task definition'):
        train_run('ppo',output,steps=8,resume=source/'model.zip')
    assert not output.exists()
    result=subprocess.run([sys.executable,'-m','parking_rl','evaluate','--algorithm','ppo',
        '--model',str(source/'model.zip'),'--episodes','1','--output',str(tmp_path/'evaluation')],
        capture_output=True,text=True,timeout=30)
    assert result.returncode==2 and 'task definition' in result.stderr
