import os
import warnings
import argparse
from pathlib import Path
from config import get_config
import torch

from lightning_module import build_mask_generator_lightning_module
from data import build_datamodule
from lightning_framework.trainer import build_trainer
from lightning_framework.metrics import build_metric_callback
from lightning_framework.utils import search_checkpoint
from utils.environment_fetcher import fetch_env_settings


os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'


def parse_option():
    parser = argparse.ArgumentParser('RockPerceptron Mask Generator training and evaluation script')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--cfg', type=str, metavar="FILE", help='path to config file', )
    group.add_argument('--resume-from-run-path', type=str,
                       help="path to folder which saves model configuration and checkpoint to resume training")

    tok_group = parser.add_mutually_exclusive_group(required=False)
    tok_group.add_argument('--tokenizer-run-path', type=str, help="path to folder which saves tokenizer checkpoint")
    tok_group.add_argument('--tokenizer-ckpt-path', type=str, help="path to tokenizer checkpoint")

    parser.add_argument(
        "--opts",
        help="Modify config options by adding 'KEY VALUE' pairs. ",
        default=None,
        nargs='+',
    )

    parser.add_argument('--batch-size', type=int, help="batch size for single GPU")
    parser.add_argument('--max-epochs', type=int, help="maximum training epochs")
    parser.add_argument('--min-epochs', type=int, help="minimum training epochs")
    parser.add_argument('--base-lr', type=float, help="base learning rate for training")
    parser.add_argument('--overfit-batches', type=int, help="overfit batches for testing or finetuning")
    parser.add_argument('--dataset-info-path', type=str, help='path to the dataset infomation file')
    parser.add_argument('--checkpoint-path', type=str, help='path to model checkpoint')
    parser.add_argument('--extra-cfg', type=str, metavar="FILE", nargs='+', help='path to extra config file')
    parser.add_argument('--experiment', type=str, help='experiment name')
    parser.add_argument('--spec-name', type=str, help='model spec name')
    parser.add_argument('--use-earlystopping', action='store_true',
                        help="whether to use early stopping to prevent overfitting")
    parser.add_argument('--use-custom-checkpointing', action='store_true',
                        help="whether to use custom checkpointing callback")
    parser.add_argument('--device', type=str, help='accelerate device to be used')
    parser.add_argument('--tokenizer-ckpt-type', type=str, default='last',
                        help="type of checkpoint to be loaded from tokenizer run path")
    parser.add_argument('--config-output-path', type=str, metavar='PATH',
                        help='root of output folder, the full path is <config-output-path>/<model_type>_<model_spec>_<tag>.yaml')
    parser.add_argument('--tag', help='tag of experiment')
    parser.add_argument('--logger', type=str,
                        help='overwrite logger if provided, can be MLFlowLogger only for now.')
    parser.add_argument('--full-dump', action='store_true',
                        help="whether to dump full config file")
    parser.add_argument('--run-ckpt-type', type=str, default='best',
                        help="type of checkpoint to be loaded from run path")
    parser.add_argument('--test-ckpt-type', type=str, default='best',
                        help="type of checkpoint to be loaded for test")
    parser.add_argument('--ignore-warnings', action='store_true',
                        help="whether to ignore warnings during execution")

    parser.add_argument('--passthrough', action='store_true',
                        help="whether to use a passthrough proxy model for training script debugging *FOR DEVELOPMENT ONLY*")

    args, unparsed = parser.parse_known_args()

    arg_mapper = {
        'tokenizer_ckpt_path': {'TRAIN_MASK_GENERATOR.TOKENIZER_CKPT_PATH': None},
        'batch_size': {'TRAIN_MASK_GENERATOR.BATCH_SIZE': None},
        'max_epochs': {'TRAIN_MASK_GENERATOR.TRAINER.max_epochs': None},
        'min_epochs': {'TRAIN_MASK_GENERATOR.TRAINER.min_epochs': None},
        'overfit_batches': {'TRAIN_MASK_GENERATOR.TRAINER.overfit_batches': None},
        'base_lr': {'TRAIN_MASK_GENERATOR.OPTIMIZER.BASE_LR': None},
        'dataset_info_path': {'DATA.DATA_PATH': None},
        'experiment': {'TRAIN_MASK_GENERATOR.EXPERIMENT_NAME': None},
        'spec_name': {'MODEL.MASK_GENERATOR.SPEC_NAME': None},
        'use_earlystopping': {'TRAIN_MASK_GENERATOR.USE_EARLYSTOPPING': None},
        'use_custom_checkpointing': {'TRAIN_MASK_GENERATOR.USE_CUSTOM_CHECKPOINTING': None},
        'device': {'TRAIN_MASK_GENERATOR.TRAINER.accelerator': None},
        'config_output_path': {'CONFIG_OUTPUT_PATH': None},
        'tag': {'TRAIN_MASK_GENERATOR.TAG': None},
        'logger': {'TRAIN_MASK_GENERATOR.LOGGER.NAME': None},
        'full_dump': {'FULL_DUMP': None},
        'checkpoint_path': {'TRAIN_MASK_GENERATOR.CKPT_PATH': None},
        'test_ckpt_type': {'TRAIN_MASK_GENERATOR.TEST_CKPT_TYPE': None},
    }
    if args.passthrough:
        arg_mapper['passthrough'] = {'TRAIN_MASK_GENERATOR.LOGGER.NAME': 'CSVLOGGER'}

    env = fetch_env_settings('configs/environment._local.yaml')

    if args.resume_from_run_path is not None:
        env_settings = [
            'ENVIRONMENT.DATA_BASE_PATH',
            env['DATA_BASE_PATH'],
            'ENVIRONMENT.RESULT_BASE_PATH',
            env['RESULT_BASE_PATH'],
            'ENVIRONMENT.PROJECT_PATH',
            env['PROJECT_PATH'],
            'ENVIRONMENT.MLFLOW_BASE_PATH',
            env['MLFLOW_BASE_PATH'],
        ]
        if args.opts is None:
            args.opts = env_settings
        else:
            args.opts.extend(env_settings)

        try:
            run_path = Path(env['MLFLOW_BASE_PATH']) / Path(args.resume_from_run_path)
            args.cfg = next(iter(run_path.rglob('*Recent.yaml'))).as_posix()
            args.checkpoint_path = search_checkpoint(run_path, mode=args.run_ckpt_path).as_posix()
        except FileNotFoundError:
            warnings.warn('Cannot find model checkpoint, the training will start from scratch')
        except Exception as e:
            warnings.warn('Error occurred while loading settings from run folder:\n{msg}'.format(msg=e.__repr__()))
            if args.cfg is None:
                raise FileNotFoundError('Cannot load configuration file')

    if args.tokenizer_run_path is not None:
        try:
            tokenizer_run_path = Path(env['MLFLOW_BASE_PATH']) / Path(args.tokenizer_run_path)
            args.tokenizer_ckpt_path = search_checkpoint(tokenizer_run_path, mode=args.tokenizer_ckpt_type).as_posix()
        except FileNotFoundError:
            warnings.warn('Cannot find tokenizer checkpoint, the tokenizer will be initialized randomly')
        except Exception as e:
            warnings.warn('Error occurred while searching tokenizer checkpoint:\n{msg}'.format(msg=e.__repr__()))

    config = get_config(args, arg_mapper)
    config.TRAIN._visible(False)
    config.TRAIN_MASK_GENERATOR._visible(True)

    if args.extra_cfg is not None:
        try:
            for cfgfile in args.extra_cfg:
                config.merge_from_file(cfgfile)
        except FileNotFoundError:
            print('{cfgfile} does not exist'.format(cfgfile=args.extra_cfg))
        except Exception:
            print('Error occurred while loading extra configuration file {cfgfile}'.format(cfgfile=args.extra_cfg))

    return args, config


def main(config, ignore_warnings=False, passthrough=False):
    if ignore_warnings:
        warnings.filterwarnings("ignore")

    datamodule = build_datamodule(config, 'mask_generator')

    tuner = None

    print('Initializing training...')
    metric_callback_start = build_metric_callback(config.TRAIN_MASK_GENERATOR.METRICS.START)
    metric_callback_end = build_metric_callback(config.TRAIN_MASK_GENERATOR.METRICS.END)
    metric_callback_mask = build_metric_callback(config.TRAIN_MASK_GENERATOR.METRICS.MASK)
    trainer, hparams = build_trainer(
        train_node=config.TRAIN_MASK_GENERATOR,
        model_node=config.MODEL.MASK_GENERATOR,
        env_node=config.ENVIRONMENT,
        extra_callbacks=[metric_callback_start, metric_callback_end, metric_callback_mask]
    )

    checkpoint_path = hparams.get('checkpoint', None)
    if checkpoint_path is not None:
        if passthrough:
            raise ValueError('passthrough mode is not compatible with checkpoint loading')

        print('Loading model parameters from checkpoint: {ckpt}'.format(ckpt=checkpoint_path))
        checkpoint = torch.load(checkpoint_path)
        maskgen_lightning_module, model_hparams = build_mask_generator_lightning_module(config, load_tokenizer_ckpt=False)
        maskgen_lightning_module.load_state_dict(checkpoint['state_dict'])
    else:
        maskgen_lightning_module, model_hparams = build_mask_generator_lightning_module(config, passthrough=passthrough)

    if config.TRAIN_MASK_GENERATOR.USE_BATCHSIZE_FINDER:
        import os
        from lightning.pytorch.tuner import Tuner
        from lightning import Trainer
        temp_trainer = Trainer(
            accelerator=config.TRAIN_MASK_GENERATOR.TRAINER.accelerator, precision=config.TRAIN_MASK_GENERATOR.TRAINER.precision,
            default_root_dir=os.path.join(config.ENVIRONMENT.RESULT_BASE_PATH, 'tuner'),
        )
        tuner = Tuner(temp_trainer)
        batch_size = tuner.scale_batch_size(maskgen_lightning_module, datamodule=datamodule, mode='binsearch')
    else:
        batch_size = config.TRAIN_MASK_GENERATOR.BATCH_SIZE
        datamodule.batch_size = batch_size
    hparams['batch_size'] = batch_size
    trainer.logger.log_hyperparams(hparams)

    if config.TRAIN_MASK_GENERATOR.TRAINER.max_epochs > 0:
        print('Start fitting procedure...')
        trainer.fit(model=maskgen_lightning_module, datamodule=datamodule)
        print('Start test procedure...')
        trainer.test(model=maskgen_lightning_module, datamodule=datamodule, ckpt_path=config.TRAIN_MASK_GENERATOR.TEST_CKPT_TYPE)
    else:
        print('Start test procedure...')
        trainer.test(model=maskgen_lightning_module, datamodule=datamodule)
    print('Start inference test...')
    trainer.predict(model=maskgen_lightning_module, datamodule=datamodule, return_predictions=False)


if __name__ == '__main__':
    args, config = parse_option()
    main(config, args.ignore_warnings, args.passthrough)