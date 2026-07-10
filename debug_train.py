from config import get_config
from train import main


class Args:
    cfg = '/mnt/WinD/python/RockPerceptron_TimeSeries/configs/Transformer_RockPerceptron_D512_L6.yaml'
    # cfg = 'D:/python/RockPerceptron_TimeSeries/configs/Transformer_RockPerceptron_D256_L6.yaml'
    # cfg = None
    # run_folder_path = None
    extra_cfg = '/mnt/WinD/python/RockPerceptron_TimeSeries/configs/Train_Data_Feature_D512.yaml'
    # extra_cfg = 'D:/python/RockPerceptron_TimeSeries/configs/Train_Data_Feature_D512.yaml'

    opts = [
        'DATA.DATAMODULE.num_workers', '0',
        'DATA.DATAMODULE.preload', 'False',
        'TRAIN.BATCH_SIZE', '2',
        'TRAIN.TRAINER.overfit_batches', '5',
        # 'TRAIN_MASK_GENERATOR.TRAINER.max_epochs', '1',
        # 'TRAIN_MASK_GENERATOR.TRAINER.min_epochs', '0'
    ]
    ignore_warnings = False
    passthrough = False

    def __init__(self):
        pass

args = Args()

arg_mapper = {
    'tokenizer_ckpt_path': {'TRAIN.TOKENIZER_CKPT_PATH': None},
    'maskgen_ckpt_path': {'MODEL.MASK_GENERATOR.CKPT_PATH': None},
    'batch_size': {'TRAIN.BATCH_SIZE': None},
    'max_epochs': {'TRAIN.TRAINER.max_epochs': None},
    'min_epochs': {'TRAIN.TRAINER.min_epochs': None},
    'overfit_batches': {'TRAIN.TRAINER.overfit_batches': None},
    'base_lr': {'TRAIN.OPTIMIZER.BASE_LR': None},
    'dataset_info_path': {'DATA.DATA_PATH': None},
    'experiment': {'TRAIN.EXPERIMENT_NAME': None},
    'spec_name': {'MODEL.SPEC_NAME': None},
    'use_earlystopping': {'TRAIN.USE_EARLYSTOPPING': None},
    'use_custom_checkpointing': {'TRAIN.USE_CUSTOM_CHECKPOINTING': None},
    'device': {'TRAIN.TRAINER.accelerator': None},
    'config_output_path': {'CONFIG_OUTPUT_PATH': None},
    'tag': {'TRAIN.TAG': None},
    'logger': {'TRAIN.LOGGER.NAME': None},
    'full_dump': {'FULL_DUMP': None},
    'checkpoint_path': {'TRAIN.CKPT_PATH': None},
}
if args.passthrough:
    arg_mapper['passthrough'] = {'TRAIN.LOGGER.NAME': 'CSVLOGGER'}

if __name__ == '__main__':
    config = get_config(args, arg_mapper)
    if args.extra_cfg is not None:
        try:
            config.merge_from_file(args.extra_cfg)
        except FileNotFoundError:
            print('{cfgfile} does not exist'.format(cfgfile=args.extra_cfg))
        except Exception:
            print('Error occurred while loading extra configuration file {cfgfile}'.format(cfgfile=args.extra_cfg))

    # main(config, args.ignore_warnings, args.passthrough)

    from data.time_series_dataset import ClassifierDataset, classifier_collate_fn
    from torch.utils.data import DataLoader
    from pathlib import Path
    import json

    with open(Path(config.ENVIRONMENT.DATA_BASE_PATH) / config.DATA.DATA_PATH, 'r', encoding='utf-8') as f:
        dataset_info = json.load(f)

    dataset = ClassifierDataset(
        dataset_info=dataset_info,
        data_root=(Path(config.ENVIRONMENT.DATA_BASE_PATH) / config.DATA.DATA_PATH).parent,
        global_maximum=1.0
    )
    dataloader =  DataLoader(
        dataset,
        batch_size=config.TRAIN.BATCH_SIZE,
        collate_fn=classifier_collate_fn
    )

    a = dataset[0]
    b = next(dataloader._get_iterator())


    ii = 0