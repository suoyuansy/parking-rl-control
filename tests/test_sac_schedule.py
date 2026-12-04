"""Exercise production SAC scheduling with real sampling and gradient updates."""
from dataclasses import replace
import torch
from stable_baselines3.common.callbacks import BaseCallback
from parking_rl.config import EnvConfig
from parking_rl.env import ParkingEnv
from parking_rl.training import build_model


def test_sac_collects_32_steps_with_fixed_weights_then_trains_8_rounds():
    env=ParkingEnv(replace(EnvConfig(),image_width=36,image_height=36))
    try:
        model=build_model('sac',env,seed=3,device='cpu')
        assert model.learning_starts==5000 and model.batch_size==128
        # Warm-up is exercised separately; measure the normal collection/update cadence here.
        model.learning_starts=0
        snapshots={}
        class Trace(BaseCallback):
            def _on_step(self):
                if self.num_timesteps in (1,32,33,64):
                    weights=torch.nn.utils.parameters_to_vector(self.model.actor.parameters()).detach().clone()
                    snapshots[self.num_timesteps]=(self.model._n_updates,weights)
                return True
        model.learn(33,callback=Trace())
        assert model.num_timesteps==64  # SB3 completes the second 32-step collection block.
        assert model.replay_buffer.size()==64
        assert {step:value[0] for step,value in snapshots.items()}=={1:0,32:0,33:8,64:8}
        assert torch.equal(snapshots[1][1],snapshots[32][1])
        assert not torch.equal(snapshots[32][1],snapshots[33][1])
        assert torch.equal(snapshots[33][1],snapshots[64][1])
        assert model._n_updates==16
    finally:
        env.close()


def test_sac_default_warmup_updates_only_after_a_completed_block_beyond_5000_steps():
    env=ParkingEnv(replace(EnvConfig(),image_width=36,image_height=36))
    try:
        model=build_model('sac',env,seed=3,device='cpu')
        model.learn(4992)
        assert model.num_timesteps==4992 and model._n_updates==0
        model.learn(32,reset_num_timesteps=False)
        assert model.num_timesteps==5024 and model._n_updates==8
    finally:
        env.close()
