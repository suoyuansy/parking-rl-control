from pathlib import Path
import numpy as np
import pytest
from parking_rl.config import EnvConfig
from parking_rl.env import ParkingEnv
from parking_rl.training import build_model, train_run
from parking_rl.evaluation import evaluate_model


@pytest.mark.parametrize('algorithm',['sac','ppo'])
def test_short_learning_save_reload_preserves_deterministic_action(tmp_path,algorithm):
    env = ParkingEnv()
    model = build_model(algorithm,env,seed=3,smoke=True)
    model.learn(16)
    obs,_ = env.reset(seed=77)
    before = model.predict(obs,deterministic=True)[0]
    model.save(tmp_path/'model')
    restored = type(model).load(tmp_path/'model.zip',device='cpu')
    np.testing.assert_allclose(before,restored.predict(obs,deterministic=True)[0],atol=1e-6)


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
    result=evaluate_model(model,EnvConfig(),tmp_path,initial_states=initial)
    assert result['episodes']==1
    assert sum(result['termination_counts'].values())==1
    assert (tmp_path/'episodes.json').is_file()
    assert (tmp_path/'trajectory_000.csv').is_file()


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
