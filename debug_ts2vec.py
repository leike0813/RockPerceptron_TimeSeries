from config import get_config
from train_ts2vec import main


class Args:
    # cfg = '/mnt/WinD/python/RockPerceptron_TimeSeries/configs/ts2vec/TS2Vec_D256_H64_L10.yaml'
    cfg = 'D:/python/RockPerceptron_TimeSeries/configs/ts2vec/TS2Vec_D64_H64_L10.yaml'
    # cfg = None
    # run_folder_path = None

    opts = [
        'DATA.DATAMODULE.num_workers', '0',
        'DATA.DATAMODULE.preload', 'False',
        'TRAIN_TS2VEC.BATCH_SIZE', '1',
        'TRAIN_TS2VEC.TRAINER.overfit_batches', '5',
        # 'TRAIN_TS2VEC.TRAINER.max_epochs', '1',
        # 'TRAIN_TS2VEC.TRAINER.min_epochs', '0'
    ]
    ignore_warnings = False
    passthrough = True

    def __init__(self):
        pass

args = Args()

arg_mapper = {
    'batch_size': {'TRAIN_TS2VEC.BATCH_SIZE': None},
    'max_epochs': {'TRAIN_TS2VEC.TRAINER.max_epochs': None},
    'min_epochs': {'TRAIN_TS2VEC.TRAINER.min_epochs': None},
    'overfit_batches': {'TRAIN_TS2VEC.TRAINER.overfit_batches': None},
    'base_lr': {'TRAIN_TS2VEC.OPTIMIZER.BASE_LR': None},
    'dataset_info_path': {'DATA.DATA_PATH': None},
    'experiment': {'TRAIN_TS2VEC.EXPERIMENT_NAME': None},
    'spec_name': {'MODEL.TOKENIZER.SPEC_NAME': None},
    'use_earlystopping': {'TRAIN_TS2VEC.USE_EARLYSTOPPING': None},
    'use_custom_checkpointing': {'TRAIN_TS2VEC.USE_CUSTOM_CHECKPOINTING': None},
    'device': {'TRAIN_TS2VEC.TRAINER.accelerator': None},
    'config_output_path': {'CONFIG_OUTPUT_PATH': None},
    'tag': {'TRAIN_TS2VEC.TAG': None},
    'logger': {'TRAIN_TS2VEC.LOGGER.NAME': None},
    'full_dump': {'FULL_DUMP': None},
    'checkpoint_path': {'TRAIN_TS2VEC.CKPT_PATH': None},
}
if args.passthrough:
    arg_mapper['passthrough'] = {'TRAIN_TS2VEC.LOGGER.NAME': 'CSVLOGGER'}

if __name__ == '__main__':
    config = get_config(args, arg_mapper)
    main(config, args.ignore_warnings, args.passthrough)

    ii = 0
