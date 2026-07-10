from config import get_config
from train_mask_generator import main


class Args:
    # cfg = '/mnt/WinD/python/RockPerceptron_TimeSeries/configs/mask_generator/Transformer_MaskGen_D256_H8_L4.yaml'
    cfg = 'D:/python/RockPerceptron_TimeSeries/configs/mask_generator/Transformer_MaskGen_D256_H8_L4.yaml'
    # cfg = None
    # run_folder_path = None

    opts = [
        'DATA.DATAMODULE.num_workers', '0',
        'DATA.DATAMODULE.preload', 'False',
        'TRAIN_MASK_GENERATOR.BATCH_SIZE', '1',
        'TRAIN_MASK_GENERATOR.TRAINER.overfit_batches', '5',
        'TRAIN_MASK_GENERATOR.CKPT_PATH', '',
        # 'TRAIN_MASK_GENERATOR.TRAINER.max_epochs', '1',
        # 'TRAIN_MASK_GENERATOR.TRAINER.min_epochs', '0'
    ]
    ignore_warnings = False
    passthrough = True

    def __init__(self):
        pass

args = Args()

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
    }
if args.passthrough:
    arg_mapper['passthrough'] = {'TRAIN_MASK_GENERATOR.LOGGER.NAME': 'CSVLOGGER'}

if __name__ == '__main__':
    config = get_config(args, arg_mapper)
    main(config, args.ignore_warnings, args.passthrough)

    ii = 0