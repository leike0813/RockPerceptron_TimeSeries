from config import get_config
from pathlib import Path
import warnings
import os
import torch
from lightning_framework.utils import search_checkpoint
from utils.environment_fetcher import fetch_env_settings
from lightning_module import build_ts2vec_lightning_module
from data import build_datamodule
from lightning_framework.trainer import build_trainer
from lightning_module.tokenized_dataset_builder_callback import TokenizedDatasetBuilderCallback


class Args:
    # cfg = '/mnt/WinD/python/RockPerceptron_TimeSeries/configs/Transformer_RockPerceptron_D512_L6.yaml'
    # cfg = 'D:/python/RockPerceptron_TimeSeries/configs/Transformer_RockPerceptron_D256_L6.yaml'
    # cfg = None
    resume_from_run_path = 'mlflow/d6401f3a337f411d8f5460631e5fb024'
    output_dir = '/mnt/Data/Datasets'
    annotation_filename = 'fd512.json'
    data_subfld_name = 'f512_1'
    dataset_info_path = 'boring_record_annotated/dataset_info.json'
    run_ckpt_type = 'last'
    # run_folder_path = None
    # extra_cfg = '/mnt/WinD/python/RockPerceptron_TimeSeries/configs/Train_Data_Feature_D512.yaml'
    # extra_cfg = 'D:/python/RockPerceptron_TimeSeries/configs/Train_Data_Feature_D512.yaml'

    opts = [
        # 'DATA.DATAMODULE.num_workers', '0',
        # 'DATA.DATAMODULE.preload', 'False',
        # 'TRAIN.BATCH_SIZE', '2',
        # 'TRAIN.TRAINER.overfit_batches', '5',
        # 'TRAIN_MASK_GENERATOR.TRAINER.max_epochs', '1',
        # 'TRAIN_MASK_GENERATOR.TRAINER.min_epochs', '0'
    ]
    ignore_warnings = False
    passthrough = False

    def __init__(self):
        pass

args = Args()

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



main(config, args.ignore_warnings)

ii = 0