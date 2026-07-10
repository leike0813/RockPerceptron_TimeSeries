import torch
from pathlib import Path
import warnings
from pytorch_framework.utils import extract_state_dict_with_prefix
from .transformer_mask_generator import MaskGenerator, MaskGenerator_PassThrough
from .statistical_mask_generator import StatisticalMaskGenerator
from .dummy_mask_generator import DummyMaskGenerator


def resolve_maskgen_hparams(config):
    hparams = {'mask-generator': config.MODEL.MASK_GENERATOR.TYPE}
    if config.MODEL.MASK_GENERATOR.TYPE == 'Transformer':
        hparams.update({
            'mask-generator-heads': config.MODEL.MASK_GENERATOR.NUM_HEADS,
            'mask-generator-layers': config.MODEL.MASK_GENERATOR.NUM_LAYERS,
            'mask-generator-mlp-ratio': config.MODEL.MASK_GENERATOR.MLP_RATIO,
        })
    elif config.MODEL.MASK_GENERATOR.TYPE == 'Statistical':
        hparams.update({
            'mask-generator-iqr-multiplier': config.MODEL.MASK_GENERATOR.STATISTICAL.IQR_MULTIPLIER,
        })
    elif config.MODEL.MASK_GENERATOR.TYPE is None or config.MODEL.MASK_GENERATOR.TYPE == 'None':
        hparams['mask-generator'] = 'None'
    else:
        raise NotImplementedError('Invalid mask generator type: {}'.format(config.MODEL.MASK_GENERATOR.TYPE))
    return hparams

def build_mask_generator(config, passthrough=False):
    if config.MODEL.MASK_GENERATOR.TYPE == 'Transformer':
        if passthrough:
            mask_generator = MaskGenerator_PassThrough()
        else:
            mask_generator = MaskGenerator(
                feature_dim=config.MODEL.DIM,
                num_heads=config.MODEL.MASK_GENERATOR.NUM_HEADS,
                num_layers=config.MODEL.MASK_GENERATOR.NUM_LAYERS,
                mlp_ratio=config.MODEL.MASK_GENERATOR.MLP_RATIO,
                positional_encoding=config.MODEL.MASK_GENERATOR.POSITIONAL_ENCODING,
            )
            mask_generator_ckpt_path = Path(config.ENVIRONMENT.MLFLOW_BASE_PATH) / config.MODEL.MASK_GENERATOR.CKPT_PATH
            if mask_generator_ckpt_path.is_file():
                print('Loading mask generator checkpoint from {}'.format(mask_generator_ckpt_path))
                maskgen_ckpt = torch.load(mask_generator_ckpt_path)['state_dict']
                maskgen_ckpt = extract_state_dict_with_prefix(maskgen_ckpt, 'model')
                mask_generator.load_state_dict(maskgen_ckpt)
            else:
                warnings.warn('No mask generator checkpoint found, the mask generator will be randomly initialized and may not be properly functional.')
    elif config.MODEL.MASK_GENERATOR.TYPE == 'Statistical':
        mask_generator = StatisticalMaskGenerator(
            iqr_multiplier=config.MODEL.MASK_GENERATOR.STATISTICAL.IQR_MULTIPLIER
        )
    elif config.MODEL.MASK_GENERATOR.TYPE is None or config.MODEL.MASK_GENERATOR.TYPE == 'None':
        mask_generator = DummyMaskGenerator()
    else:
        raise NotImplementedError('Invalid mask generator type: {}'.format(config.MODEL.MASK_GENERATOR.TYPE))
    return mask_generator, resolve_maskgen_hparams(config)