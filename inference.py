import warnings
import os
import argparse
from pathlib import Path
from config import get_config
import torch

from lightning_module import build_lightning_module, MLPPerceptron_Lightning_Module
from data import build_datamodule, HandmadeFeatureDataModule
from pytorch_framework.utils import extract_state_dict_with_prefix
from lightning_framework.trainer import build_trainer
from lightning_framework.metrics import build_metric_callback, build_roc_callback
from lightning_framework.callbacks import CSVPredictionWriter
from lightning_framework.utils import search_checkpoint
from utils.environment_fetcher import fetch_env_settings


os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'


def parse_option():
    parser = argparse.ArgumentParser('RockPerceptron inference script')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--cfg', type=str, metavar="FILE", help='path to config file', )
    group.add_argument('--resume-from-run-path', type=str,
                       help="path to folder which saves model configuration and checkpoint to resume training")

    tok_group = parser.add_mutually_exclusive_group(required=False)
    tok_group.add_argument('--tokenizer-run-path', type=str, help="path to folder which saves tokenizer checkpoint")
    tok_group.add_argument('--tokenizer-ckpt-path', type=str, help="path to tokenizer checkpoint")

    maskgen_group = parser.add_mutually_exclusive_group(required=False)
    maskgen_group.add_argument('--maskgen-run-path', type=str, help="path to folder which saves mask generator checkpoint")
    maskgen_group.add_argument('--maskgen-ckpt-path', type=str, help="path to mask generator checkpoint")

    parser.add_argument(
        "--opts",
        help="Modify config options by adding 'KEY VALUE' pairs. ",
        default=None,
        nargs='+',
    )

    parser.add_argument('--output-dir', type=str, required=True, help='Folder path to export the results')
    parser.add_argument('--dataset-info-path', type=str, help='path to the dataset infomation file')
    parser.add_argument('--checkpoint-path', type=str, help='path to model checkpoint')
    parser.add_argument('--extra-cfg', type=str, metavar="FILE", nargs='+', help='path to extra config file')
    parser.add_argument('--device', type=str, help='accelerate device to be used')
    parser.add_argument('--tokenizer-ckpt-type', type=str, default='last',
                        help="type of checkpoint to be loaded from tokenizer run path")
    parser.add_argument('--maskgen-ckpt-type', type=str, default='best',
                        help="type of checkpoint to be loaded from mask generator run path")
    parser.add_argument('--run-ckpt-type', type=str, default='best',
                        help="type of checkpoint to be loaded from run path")
    parser.add_argument('--ignore-warnings', action='store_true',
                        help="whether to ignore warnings during execution")

    args, unparsed = parser.parse_known_args()

    arg_mapper = {
        'output_dir': {'INFERENCE.WRITER.output_dir': None},
        'tokenizer_ckpt_path': {'TRAIN.TOKENIZER_CKPT_PATH': None},
        'maskgen_ckpt_path': {'MODEL.MASK_GENERATOR.CKPT_PATH': None},
        'dataset_info_path': {'DATA.DATA_PATH': None},
        'device': {'TRAIN.TRAINER.accelerator': None},
        'checkpoint_path': {'TRAIN.CKPT_PATH': None},
    }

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
            args.checkpoint_path = search_checkpoint(run_path, mode=args.run_ckpt_type).as_posix()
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

    if args.maskgen_run_path is not None:
        try:
            maskgen_run_path = Path(env['MLFLOW_BASE_PATH']) / Path(args.maskgen_run_path)
            args.maskgen_ckpt_path = search_checkpoint(maskgen_run_path, mode=args.maskgen_ckpt_type).as_posix()
        except FileNotFoundError:
            warnings.warn('Cannot find mask generator checkpoint, the mask generator will be initialized randomly')
        except Exception as e:
            warnings.warn('Error occurred while searching mask generator checkpoint:\n{msg}'.format(msg=e.__repr__()))

    config = get_config(args, arg_mapper)

    if args.extra_cfg is not None:
        try:
            for cfgfile in args.extra_cfg:
                config.merge_from_file(cfgfile)
        except FileNotFoundError:
            print('{cfgfile} does not exist'.format(cfgfile=args.extra_cfg))

    return args, config


def main(config, ignore_warnings=False):
    if ignore_warnings:
        warnings.filterwarnings("ignore")

    config.defrost()
    config.TRAIN.BATCH_SIZE = 1
    config.DATA.DATAMODULE.batch_size = 1
    config.TRAIN.LOGGER.NAME = ''
    config.freeze()

    if config.MODEL.PERCEPTRON.ARCH == 'MLP':  # To unify the inference code of RockPerceptron and MLPPerceptron
        datamodule = HandmadeFeatureDataModule.build(config)
    else:
        datamodule = build_datamodule(config, 'classifier')

    print('Initializing inference...')
    predict_writer = CSVPredictionWriter(
        output_dir=os.path.join(config.ENVIRONMENT.RESULT_BASE_PATH, config.INFERENCE.WRITER.output_dir),
    )
    trainer, hparams = build_trainer(
        train_node=config.TRAIN,
        model_node=config.MODEL,
        env_node=config.ENVIRONMENT,
        extra_callbacks=[predict_writer]
    )

    checkpoint_path = hparams.get('checkpoint', None)
    if checkpoint_path is not None:
        print('Loading model parameters from checkpoint: {ckpt}'.format(ckpt=checkpoint_path))
        checkpoint = torch.load(checkpoint_path)
        if config.MODEL.PERCEPTRON.ARCH == 'MLP':  # To unify the inference code of RockPerceptron and MLPPerceptron
            lightning_module = MLPPerceptron_Lightning_Module.build(config)
            model_hparams = lightning_module.hyper_parameters
        else:
            lightning_module, model_hparams = build_lightning_module(config, load_tokenizer_ckpt=True)
        perceptron_state_dict = extract_state_dict_with_prefix(checkpoint['state_dict'], 'perceptron', add_prefix_last=False)
        lightning_module.perceptron.load_state_dict(perceptron_state_dict)
    else:
        if config.MODEL.PERCEPTRON.ARCH == 'MLP':  # To unify the inference code of RockPerceptron and MLPPerceptron
            lightning_module = MLPPerceptron_Lightning_Module.build(config)
        else:
            lightning_module, model_hparams = build_lightning_module(config, load_tokenizer_ckpt=False)
        warnings.warn('Cannot find checkpoint, the model will be initialized randomly')

    hparams.update(model_hparams)
    trainer.logger.log_hyperparams(hparams)

    print('Start inference...')
    lightning_module.configure_inference()
    trainer.predict(model=lightning_module, datamodule=datamodule, return_predictions=False)


if __name__ == '__main__':
    args, config = parse_option()
    main(config, args.ignore_warnings)