"""Command-line environment checks, training and evaluation."""
import argparse
import json
from pathlib import Path
from .config import TASK_ID, DEFAULT_TRAINING_STEPS, load_config
from .env import ParkingEnv


def main():
    parser=argparse.ArgumentParser(description='Two-dimensional bidirectional parking with SAC/PPO')
    sub=parser.add_subparsers(dest='command',required=True)
    for name in ('check-env','train','evaluate'):
        p=sub.add_parser(name)
        p.add_argument('--config',type=Path)
    train=sub.choices['train']
    train.add_argument('--algorithm',choices=['sac','ppo'],required=True)
    train.add_argument('--output',type=Path,required=True)
    train.add_argument('--steps',type=int,default=DEFAULT_TRAINING_STEPS)
    train.add_argument('--seed',type=int,default=0)
    train.add_argument('--render',action='store_true')
    train.add_argument('--device',default='auto')
    train.add_argument('--resume',type=Path,help='Continue saved weights in a NEW output directory; replay is not restored')
    evaluate=sub.choices['evaluate']
    evaluate.add_argument('--model',type=Path,required=True)
    evaluate.add_argument('--algorithm',choices=['sac','ppo'],required=True)
    evaluate.add_argument('--output',type=Path,required=True)
    evaluate.add_argument('--episodes',type=int,default=100)
    evaluate.add_argument('--scenarios',type=Path,help='Replay an existing scenarios.json for identical layout comparisons')
    evaluate.add_argument('--allow-config-change',action='store_true',help='Explicitly label an evaluation with altered physical configuration')
    args=parser.parse_args()
    config=None if args.command=='train' and args.resume and args.config is None else load_config(args.config)
    if args.command=='check-env':
        from stable_baselines3.common.env_checker import check_env
        check_env(ParkingEnv(config))
        print('Environment interface check passed')
    elif args.command=='train':
        from .training import train_run
        print(json.dumps(train_run(args.algorithm,args.output,steps=args.steps,seed=args.seed,
                                   config=config,render=args.render,device=args.device,resume=args.resume),indent=2))
    elif args.command=='evaluate':
        from stable_baselines3 import SAC,PPO
        from .evaluation import evaluate_model
        from .provenance import file_sha256
        manifest_path=args.model.parent/'manifest.json'
        source=json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.is_file() else {}
        if source.get('task_id')!=TASK_ID:
            parser.error('Checkpoint task definition differs from the current task; use a newly trained model')
        saved=args.model.parent/'config.json'
        expected_config=load_config(saved) if saved.is_file() else None
        if args.config is None:
            if expected_config is None:
                parser.error('Supply --config or keep config.json next to the checkpoint')
            config=expected_config
        altered=expected_config is not None and config.to_dict()!=expected_config.to_dict()
        if altered and not args.allow_config_change:
            parser.error('Evaluation config differs from checkpoint config; use --allow-config-change to label this experiment')
        if source.get('algorithm',args.algorithm)!=args.algorithm:
            parser.error('Requested algorithm differs from checkpoint manifest')
        reference={'checkpoint':args.model.name,'checkpoint_sha256':file_sha256(args.model),
                   'source_run':args.model.parent.name,'source_git_commit':source.get('git_commit'),
                   'configuration_changed':altered,
                   'checkpoint_config':None if expected_config is None else expected_config.to_dict()}
        model={'sac':SAC,'ppo':PPO}[args.algorithm].load(args.model,device='auto')
        try:
            print(json.dumps(evaluate_model(model,config,args.output,episodes=args.episodes,model_reference=reference,
                                             scenarios=None if args.scenarios is None else json.loads(args.scenarios.read_text(encoding='utf-8'))),indent=2))
        except KeyboardInterrupt:
            print('EVALUATION INTERRUPTED | partial results saved; unfinished episode is not a task failure',flush=True)
            raise SystemExit(130)


if __name__=='__main__':
    main()
