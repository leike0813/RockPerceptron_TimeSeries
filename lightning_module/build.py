from pathlib import Path
import warnings
import torch
import torch.nn as nn
from pytorch_framework.optimizers import build_optimizer
from pytorch_framework.lr_schedulers import build_scheduler
from pytorch_framework.visualization import TS_Featuremap_Visualizer, TS_Mask_Visualizer
from pytorch_framework.utils import extract_state_dict_with_prefix
from lightning_framework.modules import Identity

from models.tokenizers import TS2Vec, TS2Vec_PassThrough, MLPTokenizer
from models.mask_generators import build_mask_generator, resolve_maskgen_hparams
from models.perceptron_modules import RockPerceptron, BiLSTMPerceptron, TCNPerceptron
from models.perceptron_modules.rock_perceptron import RockPerceptron_PassThrough
from .rock_perceptron_module import RockPerceptron_Lightning_Module
from .ts2vec_module import TS2Vec_Lightning_Module
from .mask_generator_module import MaskGenerator_Lightning_Module
from .proxy import build_classifier_loss_function, build_mask_generator_loss_function


def build_lightning_module(config, load_tokenizer_ckpt=True, passthrough=False):
    hparams = {}
    # ---------------TOKENIZER-------------------------
    if config.MODEL.TOKENIZER.TYPE == 'TS2Vec':
        if passthrough:
            tokenizer = TS2Vec_PassThrough(output_dims=config.MODEL.DIM)
        else:
            tokenizer = TS2Vec(
                input_dims=config.MODEL.DATA_DIM,
                output_dims=config.MODEL.DIM,
                hidden_dims=config.MODEL.TOKENIZER.HIDDEN_DIM,
                depth=config.MODEL.TOKENIZER.DEPTH,
            )
            del tokenizer._net
            if load_tokenizer_ckpt:
                tokenizer_ckpt_path = Path(config.ENVIRONMENT.MLFLOW_BASE_PATH) / config.TRAIN.TOKENIZER_CKPT_PATH
                if tokenizer_ckpt_path.is_file():
                    print('Loading tokenizer parameters from checkpoint: {ckpt}'.format(ckpt=tokenizer_ckpt_path))
                    ts2vec_ckpt = torch.load(tokenizer_ckpt_path)['state_dict']
                    ts2vec_ckpt = extract_state_dict_with_prefix(ts2vec_ckpt, 'model.net')
                    tokenizer.load_state_dict(ts2vec_ckpt)
                else:
                    warnings.warn('Cannot load checkpoint for tokenizer, use random initialization')
        hparams.update({
            'data-dim': config.MODEL.DATA_DIM,
            'feature-dim': config.MODEL.DIM,
            'tokenizer': 'TS2Vec',
            'tokenizer-hidden-dim': config.MODEL.TOKENIZER.HIDDEN_DIM,
            'tokenizer-depth': config.MODEL.TOKENIZER.DEPTH,
        })
    elif config.MODEL.TOKENIZER.TYPE == 'MLP':
        tokenizer = MLPTokenizer(
            input_dims=config.MODEL.DATA_DIM,
            output_dims=config.MODEL.DIM,
            hidden_dims=config.MODEL.TOKENIZER.HIDDEN_DIM,
        )
        hparams.update({
            'data-dim': config.MODEL.DATA_DIM,
            'feature-dim': config.MODEL.DIM,
            'tokenizer': 'MLP',
            'tokenizer-hidden-dim': config.MODEL.TOKENIZER.HIDDEN_DIM,
        })
    elif config.MODEL.TOKENIZER.TYPE == 'Identity':
        tokenizer = Identity()
        hparams.update({
            'data-dim': config.MODEL.DATA_DIM,
            'feature-dim': config.MODEL.DIM,
            'tokenizer': 'None',
        })
    else:
        raise NotImplementedError('Invalid tokenizer type: {}'.format(config.MODEL.TOKENIZER.TYPE))
    # ---------------PERCEPTRON-------------------------
    if config.MODEL.PERCEPTRON.ARCH == 'Transformer':
        if passthrough:
            perceptron = RockPerceptron_PassThrough(output_classes=config.MODEL.OUTPUT_CLASSES)
        else:
            perceptron = RockPerceptron(
                feature_dim=config.MODEL.DIM,
                output_classes=config.MODEL.OUTPUT_CLASSES,
                transformer_heads=config.MODEL.PERCEPTRON.TRANSFORMER.NUM_HEADS,
                transformer_layers=config.MODEL.PERCEPTRON.NUM_LAYERS,
                mlp_ratio=config.MODEL.PERCEPTRON.MLP_RATIO,
                dropout=config.MODEL.PERCEPTRON.DROPOUT_RATIO,
                positional_encoding=config.MODEL.POSITIONAL_ENCODING.TYPE,
            )
        hparams.update({
            'transformer-heads': config.MODEL.PERCEPTRON.TRANSFORMER.NUM_HEADS,
            'mask-strategy': 'attention mask',
            'positional-encoding': config.MODEL.POSITIONAL_ENCODING.TYPE,
        })
    elif config.MODEL.PERCEPTRON.ARCH == 'LSTM':
        perceptron = BiLSTMPerceptron(
            feature_dim=config.MODEL.DIM,
            output_classes=config.MODEL.OUTPUT_CLASSES,
            num_encoder_layers=config.MODEL.PERCEPTRON.NUM_LAYERS,
            mlp_ratio=config.MODEL.PERCEPTRON.MLP_RATIO,
            dropout=config.MODEL.PERCEPTRON.DROPOUT_RATIO,
            activation=config.MODEL.PERCEPTRON.LSTM.ACTIVATION,
            use_mask_token=config.MODEL.PERCEPTRON.LSTM.USE_MASK_TOKEN,
        )
        hparams.update({
            'perceptron-activation': config.MODEL.PERCEPTRON.LSTM.ACTIVATION,
            'mask-strategy': 'mask token' if config.MODEL.PERCEPTRON.LSTM.USE_MASK_TOKEN else 'zero out'
        })
        config.MODEL.PERCEPTRON.LSTM._visible(True)
        config.MODEL.PERCEPTRON.TRANSFORMER._visible(False)
    elif config.MODEL.PERCEPTRON.ARCH == 'TCN':
        perceptron = TCNPerceptron(
            feature_dim=config.MODEL.DIM,
            output_classes=config.MODEL.OUTPUT_CLASSES,
            num_encoder_layers=config.MODEL.PERCEPTRON.NUM_LAYERS,
            mlp_ratio=config.MODEL.PERCEPTRON.MLP_RATIO,
            dropout=config.MODEL.PERCEPTRON.DROPOUT_RATIO,
            activation=config.MODEL.PERCEPTRON.TCN.ACTIVATION,
            kernel_size=config.MODEL.PERCEPTRON.TCN.KERNEL_SIZE,
            use_dsconv=config.MODEL.PERCEPTRON.TCN.USE_DSCONV,
        )
        hparams.update({
            'perceptron-activation': config.MODEL.PERCEPTRON.TCN.ACTIVATION,
            'tcn-kernel-size': config.MODEL.PERCEPTRON.TCN.KERNEL_SIZE,
            'tcn-conv-type': 'Depthwise separable' if config.MODEL.PERCEPTRON.TCN.USE_DSCONV else 'vanilla',
            'mask-strategy': 'zero out'
        })
        config.MODEL.PERCEPTRON.TCN._visible(True)
        config.MODEL.PERCEPTRON.TRANSFORMER._visible(False)
    else:
        raise NotImplementedError('Invalid architecture: {}'.format(config.MODEL.PERCEPTRON.ARCH))
    hparams.update({
        'perceptron-arch': config.MODEL.PERCEPTRON.ARCH,
        'perceptron-layers': config.MODEL.PERCEPTRON.NUM_LAYERS,
        'perceptron-mlp-ratio': config.MODEL.PERCEPTRON.MLP_RATIO,
        'perceptron-dropout-ratio': config.MODEL.PERCEPTRON.DROPOUT_RATIO,
    })
    # ---------------MASK GENERATOR-------------------------
    if config.MODEL.MODE.lower() == 'train':
        mask_generator = config
        maskgen_hparams = resolve_maskgen_hparams(config)
    elif config.MODEL.MODE.lower() == 'inference':
        mask_generator, maskgen_hparams = build_mask_generator(config)
    hparams.update(maskgen_hparams)

    optimizer, optimizer_hparams = build_optimizer(perceptron, config.TRAIN.OPTIMIZER)
    scheduler, scheduler_hparams = build_scheduler(optimizer, config.TRAIN.LR_SCHEDULER)
    loss_fn, loss_fn_hparams = build_classifier_loss_function(config.TRAIN.LOSS_FUNC)
    hparams.update(optimizer_hparams)
    hparams.update(scheduler_hparams)
    hparams.update(loss_fn_hparams)

    return RockPerceptron_Lightning_Module(
        tokenizer=tokenizer,
        perceptron=perceptron,
        mask_generator=mask_generator,
        loss_fn=loss_fn,
        optimizer=optimizer,
        scheduler=scheduler,
        config=config,
    ), hparams


def build_ts2vec_lightning_module(config, passthrough=False):
    config.defrost()
    config.MODEL.TOKENIZER.TYPE = 'TS2Vec'
    config.MODEL.MASK_GENERATOR._visible(False)
    config.MODEL.PERCEPTRON._visible(False)
    config.MODEL.POSITIONAL_ENCODING._visible(False)
    config.MODEL.set_invisible_keys(['TYPE', 'SPEC_NAME', 'FILE_PATHS', 'MODE'])
    config.freeze()

    if passthrough:
        model = TS2Vec_PassThrough(output_dims=config.MODEL.DIM)
    else:
        model = TS2Vec(
                input_dims=config.MODEL.DATA_DIM,
                output_dims=config.MODEL.DIM,
                hidden_dims=config.MODEL.TOKENIZER.HIDDEN_DIM,
                depth=config.MODEL.TOKENIZER.DEPTH,
            )

    optimizer, optimizer_hparams = build_optimizer(model, config.TRAIN_TS2VEC.OPTIMIZER)
    scheduler, scheduler_hparams = build_scheduler(optimizer, config.TRAIN_TS2VEC.LR_SCHEDULER)
    visualizer = TS_Featuremap_Visualizer(
        basefld=config.ENVIRONMENT.RESULT_BASE_PATH,
        figsize=tuple([sz / 2.54 for sz in config.TRAIN_TS2VEC.VISUALIZER.FIGSIZE_mm]),
        dpi=config.TRAIN_TS2VEC.VISUALIZER.DPI,
    )

    hparams = {
        'data-dim': config.MODEL.DATA_DIM,
        'feature-dim': config.MODEL.DIM,
        'tokenizer': 'TS2Vec',
        'tokenizer-hidden-dim': config.MODEL.TOKENIZER.HIDDEN_DIM,
        'tokenizer-depth': config.MODEL.TOKENIZER.DEPTH,
        'max-train-length': config.TRAIN_TS2VEC.MAX_TRAIN_LENGTH,
        'temporal-unit': config.TRAIN_TS2VEC.TEMPORAL_UNIT,
    }
    hparams.update(optimizer_hparams)
    hparams.update(scheduler_hparams)
    return TS2Vec_Lightning_Module(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        config=config,
        max_train_length=config.TRAIN_TS2VEC.MAX_TRAIN_LENGTH,
        temporal_unit=config.TRAIN_TS2VEC.TEMPORAL_UNIT,
        visualizer=visualizer,
    ), hparams


def build_mask_generator_lightning_module(config, load_tokenizer_ckpt=True, passthrough=False):
    config.defrost()
    config.MODEL.MASK_GENERATOR.TYPE = 'Transformer'
    config.MODEL.MASK_GENERATOR.STATISTICAL._visible(False)
    config.MODEL.TOKENIZER._visible(False)
    config.MODEL.PERCEPTRON._visible(False)
    config.MODEL.POSITIONAL_ENCODING._visible(False)
    config.MODEL.set_invisible_keys(['TYPE', 'SPEC_NAME', 'FILE_PATHS', 'MODE'])
    config.freeze()

    if passthrough:
        tokenizer = TS2Vec_PassThrough(output_dims=config.MODEL.DIM)
    else:
        tokenizer = TS2Vec(
                input_dims=config.MODEL.DATA_DIM,
                output_dims=config.MODEL.DIM,
                hidden_dims=config.MODEL.TOKENIZER.HIDDEN_DIM,
                depth=config.MODEL.TOKENIZER.DEPTH,
            )
        del tokenizer._net
        if load_tokenizer_ckpt:
            if config.TRAIN_MASK_GENERATOR.TOKENIZER_CKPT_PATH:
                ts2vec_ckpt = torch.load(config.TRAIN_MASK_GENERATOR.TOKENIZER_CKPT_PATH)['state_dict']
                ts2vec_ckpt = extract_state_dict_with_prefix(ts2vec_ckpt, 'model.net')
                tokenizer.load_state_dict(ts2vec_ckpt)
            else:
                warnings.warn('No checkpoint path for tokenizer, use random initialization')

    model, hparams = build_mask_generator(config.MODEL, passthrough=passthrough)

    optimizer, optimizer_hparams = build_optimizer(model, config.TRAIN_MASK_GENERATOR.OPTIMIZER)
    scheduler, scheduler_hparams = build_scheduler(optimizer, config.TRAIN_MASK_GENERATOR.LR_SCHEDULER)
    loss_fn, loss_fn_hparams = build_mask_generator_loss_function(config.TRAIN_MASK_GENERATOR.LOSS_FUNC)
    visualizer = TS_Mask_Visualizer(
        basefld=config.ENVIRONMENT.RESULT_BASE_PATH,
        figsize=tuple([sz / 2.54 for sz in config.TRAIN_MASK_GENERATOR.VISUALIZER.FIGSIZE_mm]),
        dpi=config.TRAIN_MASK_GENERATOR.VISUALIZER.DPI,
    )

    hparams.update(optimizer_hparams)
    hparams.update(scheduler_hparams)
    hparams.update(loss_fn_hparams)

    return MaskGenerator_Lightning_Module(
        model=model,
        tokenizer=tokenizer,
        loss_fn=loss_fn,
        optimizer=optimizer,
        scheduler=scheduler,
        config=config,
        visualizer=visualizer,
    ), hparams