from pathlib import Path
import json
import shutil
import subprocess
import sys
from dataclasses import replace
import numpy as np
import pytest
import torch
from parking_rl.config import EnvConfig
from parking_rl.env import ParkingEnv
from parking_rl.training import build_model, train_run, RunCallback
from parking_rl.evaluation import evaluate_model


@pytest.mark.parametrize('algorithm',['sac','ppo'])
@pytest.mark.parametrize('training_device',[
    'cpu',
    pytest.param('cuda',marks=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA is not available')),
])
def test_short_learning_save_reload_preserves_deterministic_action(tmp_path,algorithm,training_device):
    env = ParkingEnv()
    try:
        model = build_model(algorithm,env,seed=3,smoke=True,device=training_device)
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
    train_run('ppo',output,steps=16,seed=1,smoke=True)
    assert (output/'model.zip').is_file()
    assert (output/'config.json').is_file()
    assert (output/'manifest.json').is_file()
    with pytest.raises(FileExistsError):
        train_run('ppo',output,steps=16,seed=1,smoke=True)


def test_evaluation_uses_explicit_initial_states_and_saves_each_episode(tmp_path):
    env=ParkingEnv()
    model=build_model('ppo',env,seed=0,smoke=True)
    initial=[[0,1.4,np.pi/2,0,0]]
    output=tmp_path/'evaluation'
    result=evaluate_model(model,EnvConfig(),output,initial_states=initial)
    assert result['episodes']==1
    assert sum(result['termination_counts'].values())==1
    assert (output/'episodes.json').is_file()
    assert (output/'trajectory_000.csv').is_file()


def test_resume_keeps_weights_and_counts_additional_steps(tmp_path):
    first=tmp_path/'first'
    second=tmp_path/'second'
    train_run('ppo',first,steps=16,seed=1,smoke=True)
    result=train_run('ppo',second,steps=8,seed=1,smoke=True,resume=first/'model.zip')
    assert result['initial_environment_steps']==16
    assert result['additional_environment_steps']==8
    assert result['actual_environment_steps']==24


def test_evaluation_does_not_overwrite_partial_results(tmp_path):
    (tmp_path/'trajectory_000.csv').write_text('previous evidence',encoding='utf-8')
    model=build_model('ppo',ParkingEnv(),smoke=True)
    with pytest.raises(FileExistsError):
        evaluate_model(model,EnvConfig(),tmp_path,initial_states=[[0,1.4,np.pi/2,0,0]])


def test_evaluation_reserves_new_directory_even_when_existing_one_is_empty(tmp_path):
    model=build_model('ppo',ParkingEnv(),smoke=True)
    with pytest.raises(FileExistsError):
        evaluate_model(model,EnvConfig(),tmp_path,initial_states=[[0,1.4,np.pi/2,0,0]])


def test_evaluation_preserves_provenance_and_geometric_violation(tmp_path):
    output=tmp_path/'evaluation'
    model=build_model('ppo',ParkingEnv(),smoke=True)
    summary=evaluate_model(model,EnvConfig(),output,initial_states=[[-8.145,8,0,-1,0]])
    rows=json.loads((output/'episodes.json').read_text())
    manifest=json.loads((output/'manifest.json').read_text())
    assert rows[0]['world_violation_m']>0
    assert rows[0]['scene_out_of_bounds']
    assert summary['max_world_violation_m']>0
    assert len(manifest['policy_sha256'])==64
    assert manifest['effective_config']['wheelbase']==2.6
    header=(output/'trajectory_000.csv').read_text().splitlines()[0]
    assert 'reward_shaping' in header and 'world_violation_m' in header


def test_resume_uses_selected_checkpoint_curriculum_not_parent_final_state(tmp_path):
    first=tmp_path/'first'
    train_run('ppo',first,steps=16,smoke=True)
    shutil.copyfile(first/'model.zip',first/'best_A.zip')
    shutil.copyfile(first/'model.state.json',first/'best_A.state.json')
    checkpoint=json.loads((first/'best_A.state.json').read_text())
    checkpoint['curriculum'].update(streak=2,best=.7)
    (first/'best_A.state.json').write_text(json.dumps(checkpoint))
    parent=json.loads((first/'manifest.json').read_text())
    parent['final_stage']='C'
    (first/'manifest.json').write_text(json.dumps(parent))
    resumed=train_run('ppo',tmp_path/'resumed',steps=8,smoke=True,resume=first/'best_A.zip')
    assert resumed['final_stage']=='A'
    restored=json.loads((tmp_path/'resumed'/'model.state.json').read_text())
    assert restored['curriculum']['streak']==2
    assert restored['curriculum']['best']==.7


def test_cli_evaluation_rejects_silent_physics_change(tmp_path):
    source=tmp_path/'run'
    train_run('ppo',source,steps=8,smoke=True)
    altered=tmp_path/'altered.json'
    altered.write_text(json.dumps(replace(EnvConfig(),wheelbase=2.8).to_dict()))
    result=subprocess.run([sys.executable,'-m','parking_rl','evaluate','--algorithm','ppo',
        '--model',str(source/'model.zip'),'--config',str(altered),'--episodes','1',
        '--output',str(tmp_path/'evaluation')],capture_output=True,text=True)
    assert result.returncode!=0
    assert 'config' in result.stderr.lower()


def test_cli_resume_stage_override_keeps_checkpoint_physics(tmp_path):
    source=tmp_path/'run'
    train_run('ppo',source,steps=8,smoke=True,config=replace(EnvConfig(),wheelbase=2.8))
    output=tmp_path/'resumed'
    result=subprocess.run([sys.executable,'-m','parking_rl','train','--algorithm','ppo',
        '--resume',str(source/'model.zip'),'--stage','B','--smoke','--steps','8',
        '--output',str(output)],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    assert json.loads((output/'config.json').read_text())['wheelbase']==2.8


def test_best_checkpoint_includes_new_validation_streak(tmp_path,monkeypatch):
    model=build_model('ppo',ParkingEnv(),smoke=True)
    model.num_timesteps=10000
    callback=RunCallback(tmp_path,EnvConfig())
    callback.init_callback(model)
    callback.num_timesteps=10000
    callback.streak=2
    callback.locals={'infos':[]}
    monkeypatch.setattr('parking_rl.training.evaluate_model',lambda *a,**k:{'success_rate':.9,'max_state_violation':0.})
    callback._on_step()
    best=json.loads((tmp_path/'best_A.state.json').read_text())
    latest=json.loads((tmp_path/'latest.state.json').read_text())
    assert best['curriculum']['streak']==3
    assert latest['curriculum']['stage']=='B'
    assert latest['curriculum']['mix'] is True
