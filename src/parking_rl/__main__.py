"""Command-line environment checks, demonstration, training and evaluation."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image
from .config import load_config
from .env import ParkingEnv


def main():
    parser=argparse.ArgumentParser(description='Two-dimensional reverse parking with SAC/PPO')
    sub=parser.add_subparsers(dest='command',required=True)
    for name in ('check-env','demo','train','evaluate'):
        p=sub.add_parser(name)
        p.add_argument('--config',type=Path)
        p.add_argument('--stage',choices=['A','B','C'])
    demo=sub.choices['demo']
    demo.add_argument('--render',action='store_true')
    demo.add_argument('--image',type=Path)
    demo.add_argument('--steps',type=int,default=100)
    demo.add_argument('--seed',type=int,default=0)
    train=sub.choices['train']
    train.add_argument('--algorithm',choices=['sac','ppo'],required=True)
    train.add_argument('--output',type=Path,required=True)
    train.add_argument('--steps',type=int,default=300000)
    train.add_argument('--seed',type=int,default=0)
    train.add_argument('--smoke',action='store_true',help='Small networks/buffers for integration tests only')
    train.add_argument('--render',action='store_true')
    train.add_argument('--device',default='auto')
    train.add_argument('--resume',type=Path,help='Continue saved weights in a NEW output directory; replay is not restored')
    evaluate=sub.choices['evaluate']
    evaluate.add_argument('--model',type=Path,required=True)
    evaluate.add_argument('--algorithm',choices=['sac','ppo'],required=True)
    evaluate.add_argument('--output',type=Path,required=True)
    evaluate.add_argument('--episodes',type=int,default=100)
    evaluate.add_argument('--allow-config-change',action='store_true',help='Explicitly label an evaluation with altered physical configuration')
    args=parser.parse_args()
    config_path=args.config
    if args.command=='train' and args.resume and config_path is None:
        config_path=args.resume.parent/'config.json'
    config=load_config(config_path)
    if args.stage:
        config=replace(config,stage=args.stage)
    if args.command=='check-env':
        from stable_baselines3.common.env_checker import check_env
        check_env(ParkingEnv(config))
        print('Environment interface check passed')
    elif args.command=='train':
        from .training import train_run
        train_config=None if args.resume and args.config is None and args.stage is None else config
        print(json.dumps(train_run(args.algorithm,args.output,args.steps,args.seed,args.smoke,train_config,args.render,args.device,args.resume),indent=2))
    elif args.command=='evaluate':
        from stable_baselines3 import SAC,PPO
        from .evaluation import evaluate_model
        from .provenance import file_sha256
        saved=args.model.parent/'config.json'
        expected_config=load_config(saved) if saved.is_file() else None
        if args.config is None:
            if expected_config is None:
                parser.error('Supply --config or keep config.json next to the checkpoint')
            config=expected_config
        altered=(expected_config is not None and
                 {k:v for k,v in config.to_dict().items() if k!='stage'}!=
                 {k:v for k,v in expected_config.to_dict().items() if k!='stage'})
        if altered and not args.allow_config_change:
            parser.error('Evaluation config differs from checkpoint config; use --allow-config-change to label this experiment')
        manifest_path=args.model.parent/'manifest.json'
        source=json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.is_file() else {}
        if source.get('algorithm',args.algorithm)!=args.algorithm:
            parser.error('Requested algorithm differs from checkpoint manifest')
        reference={'checkpoint':args.model.name,'checkpoint_sha256':file_sha256(args.model),
                   'source_run':args.model.parent.name,'source_git_commit':source.get('git_commit'),
                   'configuration_changed':altered,
                   'checkpoint_config':None if expected_config is None else expected_config.to_dict()}
        stage=args.stage or 'C'
        model={'sac':SAC,'ppo':PPO}[args.algorithm].load(args.model,device='auto')
        print(json.dumps(evaluate_model(model,config,args.output,stage=stage,episodes=args.episodes,model_reference=reference),indent=2))
    else:
        env=ParkingEnv(config,render_mode='human' if args.render else 'rgb_array')
        obs,info=env.reset(seed=args.seed)
        for _ in range(args.steps):
            # Random actions exercise the environment; this is not a trained controller.
            action=env.np_random.uniform(-1,1,2).astype(np.float32)
            obs,reward,done,truncated,info=env.step(action)
            if args.render:
                env.render()
                time.sleep(config.control_dt)
            if done or truncated:
                break
        if args.image:
            args.image.parent.mkdir(parents=True,exist_ok=True)
            from .rendering import display_frame
            Image.fromarray(display_frame(env.vehicle_state,env.scene,config,info,env.trajectory)).save(args.image)
        print(json.dumps({key:info[key] for key in ['termination_reason','sim_time','position_error_m']},indent=2))
        env.close()


if __name__=='__main__':
    main()
