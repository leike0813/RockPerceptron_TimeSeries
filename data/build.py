import os
from .time_series_datamodule import TimeSeriesDataModule
from .handmade_feature_datamodule import HandmadeFeatureDataModule


def build_datamodule(config, mode):
    assert mode in ['classifier', 'mask_generator', 'ts2vec'], f'Invalid mode: {mode}'
    config.defrost()
    additional_kwargs = config.DATA.DATAMODULE.pop('ADDITIONAL_KWARGS')
    config.DATA.DATAMODULE.mode = mode
    if mode in ['classifier', 'classifier_handmade']:
        config.DATA.DATAMODULE.batch_size = config.TRAIN.BATCH_SIZE
    elif mode == 'mask_generator':
        config.DATA.DATAMODULE.batch_size = config.TRAIN_MASK_GENERATOR.BATCH_SIZE
    else:  # ts2vec
        config.DATA.DATAMODULE.batch_size = config.TRAIN_TS2VEC.BATCH_SIZE
    config.freeze()

    return TimeSeriesDataModule(
        data_path=os.path.join(config.ENVIRONMENT.DATA_BASE_PATH, config.DATA.DATA_PATH),
        additional_kwargs=additional_kwargs.get(mode, None),
        **config.DATA.DATAMODULE
    )
