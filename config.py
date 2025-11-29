import os
import yaml
from pytorch_framework.utils import CustomCfgNode as CN
from pytorch_framework.utils import update_config
from lightning_framework import DEFAULT_ENVIRONMENT
from lightning_framework.trainer import DEFAULT_CONFIG as DEFAULT_CONFIG_TRAIN, EXAMPLE_MODEL_CONFIG
from lightning_framework.metrics import DEFAULT_CONFIG_CHANGE_POINT_DETECTION
from lightning_framework.metrics import DEFAULT_CONFIG_SEGMENTATION
from lightning_framework.metrics import DEFAULT_CONFIG_CLASSIFICATION
from pytorch_framework.loss_functions import DEFAULT_CONFIG as DEFAULT_CONFIG_LOSS_FUNCTION
from pytorch_framework.optimizers.default_config import DEFAULT_CONFIG as DEFAULT_CONFIG_OPTIMIZER
from pytorch_framework.lr_schedulers import DEFAULT_CONFIG as DEFAULT_CONFIG_LR_SCHEDULER


_C = CN()
_C.register_deprecated_key('TRAIN.LR_SCHEDULER.VERBOSE')
_C.register_deprecated_key('TRAIN_TS2VEC.LR_SCHEDULER.VERBOSE') # pytorch2.7+
_C.register_deprecated_key('TRAIN_MASK_GENERATOR.LR_SCHEDULER.VERBOSE')
_C.register_deprecated_key('DATA.DATAMODULE.max_length')
_C.register_deprecated_key('DATA.TS2VEC_TEST')
_C.register_deprecated_key('DATA.TS2VEC_TEST.LENGTH_RANGE')
_C.register_deprecated_key('DATA.TS2VEC_TEST.MAX_VOLUME')

_C.BASE = ['']

_C.ENVIRONMENT = DEFAULT_ENVIRONMENT.clone()
# -----------------------------------------------------------------------------
# Model settings
# -----------------------------------------------------------------------------
_C.MODEL = EXAMPLE_MODEL_CONFIG.clone()
_C.MODEL.TYPE = 'RockPerceptron'
_C.MODEL.ABBR.RockPerceptron = 'RP'
_C.MODEL.SPEC_NAME = 'D256_L6'
_C.MODEL.FILE_PATHS = [
    'models/__init__.py',
    'models/tokenizers/__init__.py',
    'models/tokenizers/ts2vec.py',
    'models/tokenizers/mlp_tokenizer.py',
    'models/tokenizers/ts2vec_modules/__init__.py',
    'models/tokenizers/ts2vec_modules/conv_module.py',
    'models/tokenizers/ts2vec_modules/losses.py',
    'models/tokenizers/ts2vec_modules/ts_encoder.py',
    'models/tokenizers/ts2vec_modules/utils.py',
    'models/mask_generators/__init__.py',
    'models/mask_generators/build.py',
    'models/mask_generators/transformer_mask_generator.py',
    'models/mask_generators/statistical_mask_generator.py',
    'models/mask_generators/dummy_mask_generator.py',
    'models/auxiliary_modules/__init__.py',
    'models/auxiliary_modules/positional_encoding.py',
    'models/perceptron_modules/__init__.py',
    'models/perceptron_modules/rock_perceptron.py',
    'models/perceptron_modules/bilstm.py',
    'models/perceptron_modules/tcn.py',
    'lightning_module/__init__.py',
    'lightning_module/build.py',
    'lightning_module/rock_perceptron_module.py',
]

_C.MODEL.MODE = 'train'

_C.MODEL.DATA_DIM = 4
_C.MODEL.DIM = 256
_C.MODEL.OUTPUT_CLASSES = [5, 8, 5]

_C.MODEL.TOKENIZER = CN()
_C.MODEL.TOKENIZER.TYPE = 'TS2Vec'
_C.MODEL.TOKENIZER.HIDDEN_DIM = 64
_C.MODEL.TOKENIZER.DEPTH = 10
_C.MODEL.TOKENIZER.ABBR = CN(visible=False)
_C.MODEL.TOKENIZER.ABBR.TS2Vec = 'T2V'
_C.MODEL.TOKENIZER.SPEC_NAME = 'D256_H64_L10'
_C.MODEL.TOKENIZER.FILE_PATHS = [
    'models/tokenizers/__init__.py',
    'models/tokenizers/ts2vec.py',
    'models/tokenizers/ts2vec_modules/__init__.py',
    'models/tokenizers/ts2vec_modules/conv_module.py',
    'models/tokenizers/ts2vec_modules/losses.py',
    'models/tokenizers/ts2vec_modules/ts_encoder.py',
    'models/tokenizers/ts2vec_modules/utils.py',
    'lightning_module/__init__.py',
    'lightning_module/build.py',
    'lightning_module/ts2vec_module.py',
]

_C.MODEL.MASK_GENERATOR = CN()
_C.MODEL.MASK_GENERATOR.TYPE = 'Transformer'
_C.MODEL.MASK_GENERATOR.NUM_HEADS = 8
_C.MODEL.MASK_GENERATOR.NUM_LAYERS = 4
_C.MODEL.MASK_GENERATOR.MLP_RATIO = 4.
_C.MODEL.MASK_GENERATOR.POSITIONAL_ENCODING = 'Time2Vec'
_C.MODEL.MASK_GENERATOR.STATISTICAL = CN()
_C.MODEL.MASK_GENERATOR.STATISTICAL.IQR_MULTIPLIER = 1.5
_C.MODEL.MASK_GENERATOR.ABBR = CN(visible=False)
_C.MODEL.MASK_GENERATOR.ABBR.Transformer = 'MSKGEN'
_C.MODEL.MASK_GENERATOR.SPEC_NAME = 'D256_H8_L4'
_C.MODEL.MASK_GENERATOR.FILE_PATHS = [
    'models/mask_generators/__init__.py',
    'models/mask_generators/build.py',
    'models/mask_generators/transformer_mask_generator.py',
    'models/mask_generators/statistical_mask_generator.py',
    'models/mask_generators/dummy_mask_generator.py',
    'models/auxiliary_modules/__init__.py',
    'models/auxiliary_modules/positional_encoding.py',
    'lightning_module/__init__.py',
    'lightning_module/build.py',
    'lightning_module/mask_generator_module.py',
    'models/tokenizers/__init__.py',
    'models/tokenizers/ts2vec.py',
    'models/tokenizers/ts2vec_modules/__init__.py',
    'models/tokenizers/ts2vec_modules/conv_module.py',
    'models/tokenizers/ts2vec_modules/losses.py',
    'models/tokenizers/ts2vec_modules/ts_encoder.py',
    'models/tokenizers/ts2vec_modules/utils.py',
]
_C.MODEL.MASK_GENERATOR.CKPT_PATH = ''

_C.MODEL.MASK_GENERATOR.set_typecheck_exclude_keys(['TYPE'])

_C.MODEL.POSITIONAL_ENCODING = CN()
_C.MODEL.POSITIONAL_ENCODING.TYPE = 'Time2Vec'
_C.MODEL.POSITIONAL_ENCODING.SINCOS = CN(visible=False)
_C.MODEL.POSITIONAL_ENCODING.SINCOS.MAX_LEN = 20000
_C.MODEL.POSITIONAL_ENCODING.set_typecheck_exclude_keys(['TYPE'])

_C.MODEL.PERCEPTRON = CN()
_C.MODEL.PERCEPTRON.ARCH = 'Transformer'
_C.MODEL.PERCEPTRON.NUM_LAYERS = 6
_C.MODEL.PERCEPTRON.MLP_RATIO = 4.
_C.MODEL.PERCEPTRON.DROPOUT_RATIO = 0.1
_C.MODEL.PERCEPTRON.TRANSFORMER = CN()
_C.MODEL.PERCEPTRON.TRANSFORMER.NUM_HEADS = 8
_C.MODEL.PERCEPTRON.LSTM = CN(visible=False)
_C.MODEL.PERCEPTRON.LSTM.ACTIVATION = 'relu'
_C.MODEL.PERCEPTRON.LSTM.USE_MASK_TOKEN = True
_C.MODEL.PERCEPTRON.TCN = CN(visible=False)
_C.MODEL.PERCEPTRON.TCN.ACTIVATION = 'relu'
_C.MODEL.PERCEPTRON.TCN.KERNEL_SIZE = 3
_C.MODEL.PERCEPTRON.TCN.USE_DSCONV = True
_C.MODEL.PERCEPTRON.MLP = CN(visible=False)
_C.MODEL.PERCEPTRON.MLP.INPUT_DIM = 46
_C.MODEL.PERCEPTRON.MLP.ACTIVATION = 'relu'
# -----------------------------------------------------------------------------
# Training settings
# -----------------------------------------------------------------------------
## -------------------- Main Model Training -----------------------------------
_C.TRAIN = DEFAULT_CONFIG_TRAIN.clone()

_C.TRAIN.TOKENIZER_CKPT_PATH = ''
_C.TRAIN.TOKENIZER_CKPT_TYPE = 'last'

_C.TRAIN.BATCH_SIZE = 10
_C.TRAIN.USE_BATCHSIZE_FINDER = False
_C.TRAIN.MONITOR = 'valid/epoch/loss'
_C.TRAIN.MONITOR_MODE = 'min'
# Callbacks
# Whether to use custom checkpointing callback
_C.TRAIN.USE_CUSTOM_CHECKPOINTING = True
_C.TRAIN.CHECKPOINT_TOPK = 1
_C.TRAIN.CHECKPOINT_SAVELAST = True
# Whether to use earlystopping
# could be overwritten by command line argument
_C.TRAIN.USE_EARLYSTOPPING = False
_C.TRAIN.EARLYSTOPPING_PATIENCE = 10
# Experiment name to be logged
# could be overwritten by command line argument
_C.TRAIN.EXPERIMENT_NAME = 'RockPerceptron_TimeSeries'
# Experiment tag to be used as part of run name
# could be overwritten by command line argument
_C.TRAIN.TAG = ''
_C.TRAIN.LOGGER.TAGS.TASK = 'RockPerceptron'
_C.TRAIN.LOGGER.TAGS.TYPE = 'test'
_C.TRAIN.LOGGER.CSVLOGGER.save_dir = _C.TRAIN.EXPERIMENT_NAME

# Loss function
_C.TRAIN.LOSS_FUNC = CN()
_C.TRAIN.LOSS_FUNC.OUTPUT_CLASSES = _C.MODEL.OUTPUT_CLASSES
_C.TRAIN.LOSS_FUNC.WEIGHT = [1, 1, 1]
_C.TRAIN.LOSS_FUNC.GRADE = DEFAULT_CONFIG_LOSS_FUNCTION.clone()
_C.TRAIN.LOSS_FUNC.UCS = DEFAULT_CONFIG_LOSS_FUNCTION.clone()
_C.TRAIN.LOSS_FUNC.KV = DEFAULT_CONFIG_LOSS_FUNCTION.clone()

_C.TRAIN.LOSS_FUNC.GRADE.NAME = 'Grade'
_C.TRAIN.LOSS_FUNC.GRADE.FUNC_NAME = 'OrderedCrossEntropyLoss'
_C.TRAIN.LOSS_FUNC.GRADE.OCELOSS.num_classes = 5
_C.TRAIN.LOSS_FUNC.GRADE.OCELOSS.class_values = [0, 1, 2, 3, 4]

_C.TRAIN.LOSS_FUNC.UCS.NAME = 'UCS'
_C.TRAIN.LOSS_FUNC.UCS.FUNC_NAME = 'OrderedCrossEntropyLoss'
_C.TRAIN.LOSS_FUNC.UCS.OCELOSS.num_classes = 8
_C.TRAIN.LOSS_FUNC.UCS.OCELOSS.class_values = [25, 57.5, 70, 80, 90, 100, 112.5, 150]

_C.TRAIN.LOSS_FUNC.KV.NAME = 'KV'
_C.TRAIN.LOSS_FUNC.KV.FUNC_NAME = 'OrderedCrossEntropyLoss'
_C.TRAIN.LOSS_FUNC.KV.OCELOSS.num_classes = 5
_C.TRAIN.LOSS_FUNC.KV.OCELOSS.class_values = [0.175, 0.4, 0.5, 0.6, 0.825]

# Optimizer
_C.TRAIN.OPTIMIZER = DEFAULT_CONFIG_OPTIMIZER.clone()
_C.TRAIN.OPTIMIZER.BASE_LR = 1e-5

# LR scheduler
_C.TRAIN.LR_SCHEDULER = DEFAULT_CONFIG_LR_SCHEDULER.clone()
_C.TRAIN.LR_SCHEDULER.MONITOR = _C.TRAIN.MONITOR
_C.TRAIN.LR_SCHEDULER.MONITOR_MODE = _C.TRAIN.MONITOR_MODE

_C.TRAIN.METRICS = CN()
_C.TRAIN.METRICS.GRADE = DEFAULT_CONFIG_CLASSIFICATION.clone()
_C.TRAIN.METRICS.GRADE.CATEGORY = 'Grade'
_C.TRAIN.METRICS.GRADE.APPEND_CATEGORY_NAME = True
_C.TRAIN.METRICS.GRADE.GLOBAL_PARAMS.task = 'multiclass'
_C.TRAIN.METRICS.GRADE.GLOBAL_PARAMS.num_classes = _C.MODEL.OUTPUT_CLASSES[0]
_C.TRAIN.METRICS.GRADE.TEST.pop('CohenKappa')

GRADE_CUSTOM_KAPPA = CN(visible=False)
GRADE_CUSTOM_KAPPA.VALID_GLOBAL_PARAMS = ['num_classes']
GRADE_CUSTOM_KAPPA.ALIAS = 'Kappa'
GRADE_CUSTOM_KAPPA.weights = _C.TRAIN.LOSS_FUNC.GRADE.OCELOSS.class_values

_C.TRAIN.METRICS.GRADE.TRAINING.CustomWeightedCohenKappa = GRADE_CUSTOM_KAPPA.clone()
_C.TRAIN.METRICS.GRADE.TRAINING.CustomWeightedCohenKappa.LEVEL = 3
_C.TRAIN.METRICS.GRADE.VALIDATION.CustomWeightedCohenKappa = GRADE_CUSTOM_KAPPA.clone()
_C.TRAIN.METRICS.GRADE.VALIDATION.CustomWeightedCohenKappa.LEVEL = 2
_C.TRAIN.METRICS.GRADE.TEST.CustomWeightedCohenKappa = GRADE_CUSTOM_KAPPA.clone()
_C.TRAIN.METRICS.GRADE.TEST.CustomWeightedCohenKappa.LEVEL = 2

_C.TRAIN.METRICS.UCS = DEFAULT_CONFIG_CLASSIFICATION.clone()
_C.TRAIN.METRICS.UCS.CATEGORY = 'UCS'
_C.TRAIN.METRICS.UCS.APPEND_CATEGORY_NAME = True
_C.TRAIN.METRICS.UCS.GLOBAL_PARAMS.task = 'multiclass'
_C.TRAIN.METRICS.UCS.GLOBAL_PARAMS.num_classes = _C.MODEL.OUTPUT_CLASSES[1]
_C.TRAIN.METRICS.UCS.TEST.pop('CohenKappa')

UCS_CUSTOM_KAPPA = CN(visible=False)
UCS_CUSTOM_KAPPA.VALID_GLOBAL_PARAMS = ['num_classes']
UCS_CUSTOM_KAPPA.ALIAS = 'Kappa'
UCS_CUSTOM_KAPPA.weights = _C.TRAIN.LOSS_FUNC.UCS.OCELOSS.class_values

_C.TRAIN.METRICS.UCS.TRAINING.CustomWeightedCohenKappa = UCS_CUSTOM_KAPPA.clone()
_C.TRAIN.METRICS.UCS.TRAINING.CustomWeightedCohenKappa.LEVEL = 3
_C.TRAIN.METRICS.UCS.VALIDATION.CustomWeightedCohenKappa = UCS_CUSTOM_KAPPA.clone()
_C.TRAIN.METRICS.UCS.VALIDATION.CustomWeightedCohenKappa.LEVEL = 2
_C.TRAIN.METRICS.UCS.TEST.CustomWeightedCohenKappa = UCS_CUSTOM_KAPPA.clone()
_C.TRAIN.METRICS.UCS.TEST.CustomWeightedCohenKappa.LEVEL = 2

_C.TRAIN.METRICS.KV = DEFAULT_CONFIG_CLASSIFICATION.clone()
_C.TRAIN.METRICS.KV.CATEGORY = 'KV'
_C.TRAIN.METRICS.KV.APPEND_CATEGORY_NAME = True
_C.TRAIN.METRICS.KV.GLOBAL_PARAMS.task = 'multiclass'
_C.TRAIN.METRICS.KV.GLOBAL_PARAMS.num_classes = _C.MODEL.OUTPUT_CLASSES[2]
_C.TRAIN.METRICS.KV.TEST.pop('CohenKappa')

KV_CUSTOM_KAPPA = CN(visible=False)
KV_CUSTOM_KAPPA.VALID_GLOBAL_PARAMS = ['num_classes']
KV_CUSTOM_KAPPA.ALIAS = 'Kappa'
KV_CUSTOM_KAPPA.weights = _C.TRAIN.LOSS_FUNC.KV.OCELOSS.class_values

_C.TRAIN.METRICS.KV.TRAINING.CustomWeightedCohenKappa = KV_CUSTOM_KAPPA.clone()
_C.TRAIN.METRICS.KV.TRAINING.CustomWeightedCohenKappa.LEVEL = 3
_C.TRAIN.METRICS.KV.VALIDATION.CustomWeightedCohenKappa = KV_CUSTOM_KAPPA.clone()
_C.TRAIN.METRICS.KV.VALIDATION.CustomWeightedCohenKappa.LEVEL = 2
_C.TRAIN.METRICS.KV.TEST.CustomWeightedCohenKappa = KV_CUSTOM_KAPPA.clone()
_C.TRAIN.METRICS.KV.TEST.CustomWeightedCohenKappa.LEVEL = 2

## -------------------- TS2Vec Training -----------------------------------
_C.TRAIN_TS2VEC = DEFAULT_CONFIG_TRAIN.clone()
_C.TRAIN_TS2VEC._visible(False)
_C.TRAIN_TS2VEC.MAX_TRAIN_LENGTH = 5000
_C.TRAIN_TS2VEC.TEMPORAL_UNIT = 0

_C.TRAIN_TS2VEC.BATCH_SIZE = 8
_C.TRAIN_TS2VEC.USE_BATCHSIZE_FINDER = False
_C.TRAIN_TS2VEC.MONITOR = 'valid/epoch/loss'
_C.TRAIN_TS2VEC.MONITOR_MODE = 'min'
_C.TRAIN_TS2VEC.TEST_CKPT_TYPE = 'last'
# Callbacks
# Whether to use custom checkpointing callback
_C.TRAIN_TS2VEC.USE_CUSTOM_CHECKPOINTING = True
_C.TRAIN_TS2VEC.CHECKPOINT_TOPK = 1
_C.TRAIN_TS2VEC.CHECKPOINT_SAVELAST = True
# Whether to use earlystopping
# could be overwritten by command line argument
_C.TRAIN_TS2VEC.USE_EARLYSTOPPING = False
_C.TRAIN_TS2VEC.EARLYSTOPPING_PATIENCE = 10
# Experiment name to be logged
# could be overwritten by command line argument
_C.TRAIN_TS2VEC.EXPERIMENT_NAME = 'TS2Vec'
# Experiment tag to be used as part of run name
# could be overwritten by command line argument
_C.TRAIN_TS2VEC.TAG = ''
_C.TRAIN_TS2VEC.LOGGER.TAGS.TASK = 'TS2Vec tokenizer'
_C.TRAIN_TS2VEC.LOGGER.TAGS.TYPE = 'test'
_C.TRAIN_TS2VEC.LOGGER.CSVLOGGER.save_dir = _C.TRAIN_TS2VEC.EXPERIMENT_NAME

_C.TRAIN_TS2VEC.set_typecheck_exclude_keys(['MAX_TRAIN_LENGTH'])
# Optimizer
_C.TRAIN_TS2VEC.OPTIMIZER = DEFAULT_CONFIG_OPTIMIZER.clone()
_C.TRAIN_TS2VEC.OPTIMIZER.BASE_LR = 1e-5

# LR scheduler
_C.TRAIN_TS2VEC.LR_SCHEDULER = DEFAULT_CONFIG_LR_SCHEDULER.clone()
_C.TRAIN_TS2VEC.LR_SCHEDULER.MONITOR = _C.TRAIN_TS2VEC.MONITOR
_C.TRAIN_TS2VEC.LR_SCHEDULER.MONITOR_MODE = _C.TRAIN_TS2VEC.MONITOR_MODE

_C.TRAIN_TS2VEC.VISUALIZER = CN(visible=False)
_C.TRAIN_TS2VEC.VISUALIZER.FIGSIZE_mm = [16, 10]
_C.TRAIN_TS2VEC.VISUALIZER.DPI = 300

## -------------------- Mask Generator Training -----------------------------------
_C.TRAIN_MASK_GENERATOR = DEFAULT_CONFIG_TRAIN.clone()
_C.TRAIN_MASK_GENERATOR._visible(False)

_C.TRAIN_MASK_GENERATOR.TOKENIZER_CKPT_PATH = ''

_C.TRAIN_MASK_GENERATOR.BATCH_SIZE = 8
_C.TRAIN_MASK_GENERATOR.USE_BATCHSIZE_FINDER = False
_C.TRAIN_MASK_GENERATOR.MONITOR = 'valid/epoch/loss'
_C.TRAIN_MASK_GENERATOR.MONITOR_MODE = 'min'
# Callbacks
# Whether to use custom checkpointing callback
_C.TRAIN_MASK_GENERATOR.USE_CUSTOM_CHECKPOINTING = True
_C.TRAIN_MASK_GENERATOR.CHECKPOINT_TOPK = 1
_C.TRAIN_MASK_GENERATOR.CHECKPOINT_SAVELAST = True
# Whether to use earlystopping
# could be overwritten by command line argument
_C.TRAIN_MASK_GENERATOR.USE_EARLYSTOPPING = False
_C.TRAIN_MASK_GENERATOR.EARLYSTOPPING_PATIENCE = 5
# Experiment name to be logged
# could be overwritten by command line argument
_C.TRAIN_MASK_GENERATOR.EXPERIMENT_NAME = 'RP_Mask_Generator'
# Experiment tag to be used as part of run name
# could be overwritten by command line argument
_C.TRAIN_MASK_GENERATOR.TAG = ''
_C.TRAIN_MASK_GENERATOR.LOGGER.TAGS.TASK = 'RockPerceptron Mask Generator'
_C.TRAIN_MASK_GENERATOR.LOGGER.TAGS.TYPE = 'test'
_C.TRAIN_MASK_GENERATOR.LOGGER.CSVLOGGER.save_dir = _C.TRAIN_MASK_GENERATOR.EXPERIMENT_NAME

_C.TRAIN_MASK_GENERATOR.LOSS_FUNC = CN()
_C.TRAIN_MASK_GENERATOR.LOSS_FUNC.WEIGHT = [1, 1, 1]

_C.TRAIN_MASK_GENERATOR.LOSS_FUNC.START = CN()
_C.TRAIN_MASK_GENERATOR.LOSS_FUNC.START.SMOOTH_SIGMA = 2.0

_C.TRAIN_MASK_GENERATOR.LOSS_FUNC.START.BCE = DEFAULT_CONFIG_LOSS_FUNCTION.clone()
_C.TRAIN_MASK_GENERATOR.LOSS_FUNC.START.BCE.NAME = 'Start_CE'
_C.TRAIN_MASK_GENERATOR.LOSS_FUNC.START.BCE.FUNC_NAME = 'GeneralizedBinaryFocalLoss'
_C.TRAIN_MASK_GENERATOR.LOSS_FUNC.START.BCE.WEIGHT = 0.5
_C.TRAIN_MASK_GENERATOR.LOSS_FUNC.START.BCE.FOCALLOSS.alpha = 0.1

_C.TRAIN_MASK_GENERATOR.LOSS_FUNC.START.POS = DEFAULT_CONFIG_LOSS_FUNCTION.clone()
_C.TRAIN_MASK_GENERATOR.LOSS_FUNC.START.POS.NAME = 'Start_POS'
_C.TRAIN_MASK_GENERATOR.LOSS_FUNC.START.POS.FUNC_NAME = 'PositionLoss'
_C.TRAIN_MASK_GENERATOR.LOSS_FUNC.START.POS.WEIGHT = 0.5

_C.TRAIN_MASK_GENERATOR.LOSS_FUNC.END = CN()
_C.TRAIN_MASK_GENERATOR.LOSS_FUNC.END.SMOOTH_SIGMA = 2.0

_C.TRAIN_MASK_GENERATOR.LOSS_FUNC.END.BCE = DEFAULT_CONFIG_LOSS_FUNCTION.clone()
_C.TRAIN_MASK_GENERATOR.LOSS_FUNC.END.BCE.NAME = 'End_CE'
_C.TRAIN_MASK_GENERATOR.LOSS_FUNC.END.BCE.FUNC_NAME = 'GeneralizedBinaryFocalLoss'
_C.TRAIN_MASK_GENERATOR.LOSS_FUNC.END.BCE.WEIGHT = 0.5
_C.TRAIN_MASK_GENERATOR.LOSS_FUNC.END.BCE.FOCALLOSS.alpha = 0.1

_C.TRAIN_MASK_GENERATOR.LOSS_FUNC.END.POS = DEFAULT_CONFIG_LOSS_FUNCTION.clone()
_C.TRAIN_MASK_GENERATOR.LOSS_FUNC.END.POS.NAME = 'End_POS'
_C.TRAIN_MASK_GENERATOR.LOSS_FUNC.END.POS.FUNC_NAME = 'PositionLoss'
_C.TRAIN_MASK_GENERATOR.LOSS_FUNC.END.POS.WEIGHT = 0.5

_C.TRAIN_MASK_GENERATOR.LOSS_FUNC.MASK = DEFAULT_CONFIG_LOSS_FUNCTION.clone()
_C.TRAIN_MASK_GENERATOR.LOSS_FUNC.MASK.NAME = 'Mask'
_C.TRAIN_MASK_GENERATOR.LOSS_FUNC.MASK.FUNC_NAME = 'BinaryFocalLoss'
_C.TRAIN_MASK_GENERATOR.LOSS_FUNC.MASK.FOCALLOSS.alpha = 0.3

_C.TRAIN_MASK_GENERATOR.OPTIMIZER = DEFAULT_CONFIG_OPTIMIZER.clone()
_C.TRAIN_MASK_GENERATOR.OPTIMIZER.BASE_LR = 1e-5

# LR scheduler
_C.TRAIN_MASK_GENERATOR.LR_SCHEDULER = DEFAULT_CONFIG_LR_SCHEDULER.clone()
_C.TRAIN_MASK_GENERATOR.LR_SCHEDULER.MONITOR = _C.TRAIN_MASK_GENERATOR.MONITOR
_C.TRAIN_MASK_GENERATOR.LR_SCHEDULER.MONITOR_MODE = _C.TRAIN_MASK_GENERATOR.MONITOR_MODE

_C.TRAIN_MASK_GENERATOR.METRICS = CN(visible=False)
_C.TRAIN_MASK_GENERATOR.METRICS.START = DEFAULT_CONFIG_CHANGE_POINT_DETECTION.clone()
_C.TRAIN_MASK_GENERATOR.METRICS.START.CATEGORY = 'Start'
_C.TRAIN_MASK_GENERATOR.METRICS.START.APPEND_CATEGORY_NAME = True
_C.TRAIN_MASK_GENERATOR.METRICS.START.TEST.EarlyDetectionRate.tolerance = 10
_C.TRAIN_MASK_GENERATOR.METRICS.START.TEST.LateDetectionRate.tolerance = 10

_C.TRAIN_MASK_GENERATOR.METRICS.END = DEFAULT_CONFIG_CHANGE_POINT_DETECTION.clone()
_C.TRAIN_MASK_GENERATOR.METRICS.END.CATEGORY = 'End'
_C.TRAIN_MASK_GENERATOR.METRICS.END.APPEND_CATEGORY_NAME = True
_C.TRAIN_MASK_GENERATOR.METRICS.END.TEST.EarlyDetectionRate.tolerance = 3
_C.TRAIN_MASK_GENERATOR.METRICS.END.TEST.LateDetectionRate.tolerance = 3

_C.TRAIN_MASK_GENERATOR.METRICS.MASK = DEFAULT_CONFIG_SEGMENTATION.clone()
_C.TRAIN_MASK_GENERATOR.METRICS.MASK.CATEGORY = 'Mask'
_C.TRAIN_MASK_GENERATOR.METRICS.MASK.APPEND_CATEGORY_NAME = True

_C.TRAIN_MASK_GENERATOR.VISUALIZER = CN(visible=False)
_C.TRAIN_MASK_GENERATOR.VISUALIZER.FIGSIZE_mm = [8, 5]
_C.TRAIN_MASK_GENERATOR.VISUALIZER.DPI = 300
# -----------------------------------------------------------------------------
# Data settings
# -----------------------------------------------------------------------------
_C.DATA = CN()
# Dataset name
_C.DATA.DATA_PATH = ''
_C.DATA.DATAMODULE = CN()
_C.DATA.DATAMODULE.mode = 'classifier'
_C.DATA.DATAMODULE.batch_size = _C.TRAIN.BATCH_SIZE
_C.DATA.DATAMODULE.val_volume = 40
_C.DATA.DATAMODULE.test_volume = 120
_C.DATA.DATAMODULE.global_maximum = [10, 4000, 20000, 20]
_C.DATA.DATAMODULE.num_workers = 0
_C.DATA.DATAMODULE.shuffle = True
_C.DATA.DATAMODULE.preload = True
_C.DATA.DATAMODULE.seed = 33

_C.DATA.DATAMODULE.ADDITIONAL_KWARGS = CN(visible=False)
_C.DATA.DATAMODULE.ADDITIONAL_KWARGS.classifier = CN()
_C.DATA.DATAMODULE.ADDITIONAL_KWARGS.classifier.fit = CN()
_C.DATA.DATAMODULE.ADDITIONAL_KWARGS.classifier.fit.output_mask = True
_C.DATA.DATAMODULE.ADDITIONAL_KWARGS.classifier.predict = CN()
_C.DATA.DATAMODULE.ADDITIONAL_KWARGS.classifier.predict.output_mask = True
_C.DATA.DATAMODULE.ADDITIONAL_KWARGS.mask_generator = CN()
_C.DATA.DATAMODULE.ADDITIONAL_KWARGS.mask_generator.predict = CN()
_C.DATA.DATAMODULE.ADDITIONAL_KWARGS.mask_generator.predict.abnormal_only = True
_C.DATA.DATAMODULE.ADDITIONAL_KWARGS.ts2vec = CN()
_C.DATA.DATAMODULE.ADDITIONAL_KWARGS.ts2vec.predict = CN()
_C.DATA.DATAMODULE.ADDITIONAL_KWARGS.ts2vec.predict.length_range = [1000, 2000]
_C.DATA.DATAMODULE.ADDITIONAL_KWARGS.ts2vec.predict.max_volume = 200
_C.DATA.DATAMODULE.ADDITIONAL_KWARGS.ts2vec.predict.set_typecheck_exclude_keys(['length_range'])

_C.DATA.DATAMODULE.set_typecheck_exclude_keys(['test_volume', 'global_maximum'])
# -----------------------------------------------------------------------------
# Inference settings
# -----------------------------------------------------------------------------
_C.INFERENCE = CN(visible=False)
_C.INFERENCE.WRITER = CN()
_C.INFERENCE.WRITER.output_dir = ''

_C.INFERENCE.TS2VEC = CN()
_C.INFERENCE.TS2VEC.WRITER = CN()
_C.INFERENCE.TS2VEC.WRITER.output_dir = ''
_C.INFERENCE.TS2VEC.WRITER.annotation_filename = 'feature_dataset_info.json'
_C.INFERENCE.TS2VEC.WRITER.data_subfld_name = 'feature_data'
# -----------------------------------------------------------------------------
# Misc
# -----------------------------------------------------------------------------
# Path to output folder, overwritten by command line argument
_C.CONFIG_OUTPUT_PATH = 'configs'
_C.FULL_DUMP = False

_C.set_invisible_keys(['FULL_DUMP'])


def get_default_config():
    return _C.clone()


def get_config(args, arg_mapper):
    """Get a yacs CfgNode object with default values."""
    # Return a clone so that the defaults will not be altered
    # This is for the "local variable" use pattern
    config = get_default_config()
    update_config(config, args, arg_mapper)

    return config