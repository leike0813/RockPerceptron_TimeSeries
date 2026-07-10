import warnings
import os
import argparse
from pathlib import Path
from config import get_config
import torch

from lightning_module import build_ts2vec_lightning_module
from data import build_datamodule
from lightning_framework.trainer import build_trainer
from lightning_framework.utils import search_checkpoint
from utils.environment_fetcher import fetch_env_settings
from lightning_module.tokenized_dataset_builder_callback import TokenizedDatasetBuilderCallback


def parse_option():
    parser = argparse.ArgumentParser('TS2Vec inference script')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--cfg', type=str, metavar="FILE", help='path to config file', )
    group.add_argument('--resume-from-run-path', type=str,
                       help="path to folder which saves model configuration and checkpoint to resume training")

    parser.add_argument(
        "--opts",
        help="Modify config options by adding 'KEY VALUE' pairs. ",
        default=None,
        nargs='+',
    )

    parser.add_argument('--output-dir', type=str, required=True, help='Folder path to export the new dataset')
    parser.add_argument('--annotation-filename', type=str, required=True, help="File name of the new dataset info json")
    parser.add_argument('--data-subfld-name', type=str, help="subfolder name to store the data files")
    parser.add_argument('--run-ckpt-type', type=str, default='last', help="type of checkpoint to be loaded from run path")
    parser.add_argument('--dataset-info-path', type=str, help='path to the original dataset infomation file')
    parser.add_argument('--checkpoint-path', type=str, help='path to model checkpoint')
    parser.add_argument('--extra-cfg', type=str, metavar="FILE", nargs='+', help='path to extra config file')
    parser.add_argument('--device', type=str, help='accelerate device to be used')
    parser.add_argument('--ignore-warnings', action='store_true',
                        help="whether to ignore warnings during execution")

    args, unparsed = parser.parse_known_args()

    arg_mapper = {
        'output_dir': {'INFERENCE.TS2VEC.WRITER.output_dir': None},
        'annotation_filename': {'INFERENCE.TS2VEC.WRITER.annotation_filename': None},
        'data_subfld_name': {'INFERENCE.TS2VEC.WRITER.data_subfld_name': None},
        'dataset_info_path': {'DATA.DATA_PATH': None},
        'device': {'TRAIN_TS2VEC.TRAINER.accelerator': None},
        'checkpoint_path': {'TRAIN_TS2VEC.CKPT_PATH': None},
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

    config = get_config(args, arg_mapper)

    if args.extra_cfg is not None:
        try:
            for cfgfile in args.extra_cfg:
                config.merge_from_file(cfgfile)
        except FileNotFoundError:
            print('{cfgfile} does not exist'.format(cfgfile=args.extra_cfg))
        except Exception:
            print('Error occurred while loading extra configuration file {cfgfile}'.format(cfgfile=args.extra_cfg))

    return args, config


def main(config, ignore_warnings=False):
    if ignore_warnings:
        warnings.filterwarnings("ignore")
    config.defrost()
    config.TRAIN_TS2VEC.BATCH_SIZE = 1
    config.DATA.DATAMODULE.batch_size = 1
    config.DATA.DATAMODULE.ADDITIONAL_KWARGS.ts2vec.predict.length_range = None
    config.DATA.DATAMODULE.ADDITIONAL_KWARGS.ts2vec.predict.max_volume = 1e20
    config.TRAIN_TS2VEC.LOGGER.NAME = ''
    config.freeze()

    datamodule = build_datamodule(config, 'ts2vec')

    ts2vec_lightning_module, hparams = build_ts2vec_lightning_module(config)
    ts2vec_lightning_module.visualizer = None

    print('Initializing inference...')
    predict_writer = TokenizedDatasetBuilderCallback(
        output_dir=os.path.join(config.ENVIRONMENT.DATA_BASE_PATH, config.INFERENCE.TS2VEC.WRITER.output_dir),
        annotation_filename=config.INFERENCE.TS2VEC.WRITER.annotation_filename,
        data_subfld_name=config.INFERENCE.TS2VEC.WRITER.data_subfld_name,
    )
    trainer, train_hparams = build_trainer(
        train_node=config.TRAIN_TS2VEC,
        model_node=config.MODEL.TOKENIZER,
        env_node=config.ENVIRONMENT,
        extra_callbacks=[predict_writer],
    )
    hparams.update(train_hparams)

    checkpoint_path = train_hparams.get('checkpoint', None)
    if checkpoint_path is not None:
        print('Loading model parameters from checkpoint: {ckpt}'.format(ckpt=checkpoint_path))
        checkpoint = torch.load(checkpoint_path)
        ts2vec_lightning_module.load_state_dict(checkpoint['state_dict'])

    trainer.logger.log_hyperparams(hparams)

    print('Start inference...')
    trainer.predict(model=ts2vec_lightning_module, datamodule=datamodule, return_predictions=False)


if __name__ == '__main__':
    args, config = parse_option()
    main(config, args.ignore_warnings)
