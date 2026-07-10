import os
import torch
from pathlib import Path
import json

from pytorch_framework.utils import extract_state_dict_with_prefix
from pytorch_framework.utils import CustomCfgNode as CN
from lightning_framework.utils import search_checkpoint
from lightning_framework.trainer import build_trainer

from models.perceptron_modules import RockPerceptron
from models.tokenizers import TS2Vec
from lightning_module import build_ts2vec_lightning_module
from data import ClassifierDataset, TimeSeriesDataModule
from lightning_module.tokenized_dataset_builder_callback import TokenizedDatasetBuilderCallback


tokenizer_ckpt_path = search_checkpoint("/mnt/Databases/mlflow/d6401f3a337f411d8f5460631e5fb024", 'last')
tokenizer_ckpt = torch.load(tokenizer_ckpt_path, map_location='cuda', weights_only=False)
# tokenizer_weight = extract_state_dict_with_prefix(tokenizer_ckpt['state_dict'], 'model.net')
# perceptron_ckpt_path = search_checkpoint("/mnt/Databases/mlflow/48cd3b6cac7d43d5b4a2532cc6b97ab9", 'best')
# perceptron_ckpt = torch.load(perceptron_ckpt_path, map_location='cuda', weights_only=False)
# perceptron_weight = extract_state_dict_with_prefix(perceptron_ckpt['state_dict'], 'perceptron', add_prefix_last=False)
#
# tokenizer = TS2Vec(input_dims=4, hidden_dims=128).cuda()
# del tokenizer._net
# tokenizer.load_state_dict(tokenizer_weight)
# tokenizer.eval()
# perceptron = RockPerceptron().cuda()
# perceptron.load_state_dict(perceptron_weight)
# perceptron.eval()

TS_Module_Config = CN()
TS_Module_Config.MODEL = CN()
TS_Module_Config.MODEL.MASK_GENERATOR = CN()
TS_Module_Config.MODEL.POSITIONAL_ENCODING = CN()
TS_Module_Config.MODEL.PERCEPTRON = CN()
TS_Module_Config.MODEL.DATA_DIM = 4
TS_Module_Config.MODEL.DIM = 512
TS_Module_Config.MODEL.OUTPUT_CLASSES = [5, 8, 5]

TS_Module_Config.MODEL.TOKENIZER = CN()
TS_Module_Config.MODEL.TOKENIZER.TYPE = 'TS2Vec'
TS_Module_Config.MODEL.TOKENIZER.HIDDEN_DIM = 128
TS_Module_Config.MODEL.TOKENIZER.DEPTH = 10
TS_Module_Config.MODEL.TOKENIZER.ABBR = CN(visible=False)
TS_Module_Config.MODEL.TOKENIZER.ABBR.TS2Vec = 'T2V'
TS_Module_Config.MODEL.TOKENIZER.SPEC_NAME = 'D512_H128_L10'

TS_Module_Config.TRAIN_TS2VEC = CN()
TS_Module_Config.TRAIN_TS2VEC._visible(False)
TS_Module_Config.TRAIN_TS2VEC.MAX_TRAIN_LENGTH = 5000
TS_Module_Config.TRAIN_TS2VEC.TEMPORAL_UNIT = 0
TS_Module_Config.TRAIN_TS2VEC.set_typecheck_exclude_keys(['MAX_TRAIN_LENGTH'])
TS_Module_Config.TRAIN_TS2VEC.CKPT_PATH = ''
TS_Module_Config.TRAIN_TS2VEC.TEST_CKPT_TYPE = 'best'
TS_Module_Config.TRAIN_TS2VEC.TRAINER_ROOT_DIR = 'train'
TS_Module_Config.TRAIN_TS2VEC.EXPERIMENT_NAME = 'Default'
TS_Module_Config.TRAIN_TS2VEC.TAG = 'N/A'
TS_Module_Config.TRAIN_TS2VEC.LOG_LEARNINGRATE = False
TS_Module_Config.TRAIN_TS2VEC.LOG_LOSS = False
TS_Module_Config.TRAIN_TS2VEC.USE_EARLYSTOPPING = False
TS_Module_Config.TRAIN_TS2VEC.USE_CUSTOM_CHECKPOINTING = False
TS_Module_Config.TRAIN_TS2VEC.LOG_CHECKPOINT_ON_EXCEPTION = []
TS_Module_Config.TRAIN_TS2VEC.LOGGER = CN()
TS_Module_Config.TRAIN_TS2VEC.LOGGER.NAME = 'None'
TS_Module_Config.TRAIN_TS2VEC.TRAINER = CN()
TS_Module_Config.TRAIN_TS2VEC.TRAINER.precision = '16-mixed'
TS_Module_Config.TRAIN_TS2VEC.TRAINER.accelerator = 'gpu'
TS_Module_Config.TRAIN_TS2VEC.TRAINER.strategy = 'auto'
# Optimizer
TS_Module_Config.TRAIN_TS2VEC.OPTIMIZER = CN()
TS_Module_Config.TRAIN_TS2VEC.OPTIMIZER.NAME = 'AdamW'
TS_Module_Config.TRAIN_TS2VEC.OPTIMIZER.BASE_LR = 1e-5
TS_Module_Config.TRAIN_TS2VEC.OPTIMIZER.WEIGHT_DECAY = 0.01
# AdamW optimizer parameters
TS_Module_Config.TRAIN_TS2VEC.OPTIMIZER.ADAMW = CN(visible=False)
TS_Module_Config.TRAIN_TS2VEC.OPTIMIZER.ADAMW.eps = 1e-8
TS_Module_Config.TRAIN_TS2VEC.OPTIMIZER.ADAMW.betas = (0.9, 0.999)
# LR scheduler
TS_Module_Config.TRAIN_TS2VEC.LR_SCHEDULER = CN()
TS_Module_Config.TRAIN_TS2VEC.LR_SCHEDULER.NAME = 'CyclicLR'
TS_Module_Config.TRAIN_TS2VEC.LR_SCHEDULER.MONITOR = 'valid/epoch/loss'
TS_Module_Config.TRAIN_TS2VEC.LR_SCHEDULER.MONITOR_MODE = 'min'
TS_Module_Config.TRAIN_TS2VEC.LR_SCHEDULER.INTERVAL = 'epoch'
TS_Module_Config.TRAIN_TS2VEC.LR_SCHEDULER.FREQUENCY = 1
# CyclicLR parameters
TS_Module_Config.TRAIN_TS2VEC.LR_SCHEDULER.CYCLICLR = CN(visible=False)
TS_Module_Config.TRAIN_TS2VEC.LR_SCHEDULER.CYCLICLR.base_lr = 5e-4
TS_Module_Config.TRAIN_TS2VEC.LR_SCHEDULER.CYCLICLR.max_lr = 1e-3
TS_Module_Config.TRAIN_TS2VEC.LR_SCHEDULER.CYCLICLR.step_size_up = 2000
TS_Module_Config.TRAIN_TS2VEC.LR_SCHEDULER.CYCLICLR.step_size_down = 2000
TS_Module_Config.TRAIN_TS2VEC.LR_SCHEDULER.CYCLICLR.mode = 'triangular'
TS_Module_Config.TRAIN_TS2VEC.LR_SCHEDULER.CYCLICLR.gamma = 1.
TS_Module_Config.TRAIN_TS2VEC.LR_SCHEDULER.CYCLICLR.cycle_momentum = True
TS_Module_Config.TRAIN_TS2VEC.LR_SCHEDULER.CYCLICLR.base_momentum = 0.8
TS_Module_Config.TRAIN_TS2VEC.LR_SCHEDULER.CYCLICLR.max_momentum = 0.9

TS_Module_Config.TRAIN_TS2VEC.VISUALIZER = CN(visible=False)
TS_Module_Config.TRAIN_TS2VEC.VISUALIZER.FIGSIZE_mm = [16, 10]
TS_Module_Config.TRAIN_TS2VEC.VISUALIZER.DPI = 300

TS_Module_Config.ENVIRONMENT = CN()
TS_Module_Config.ENVIRONMENT.PROJECT_PATH = '/mnt/WinD/python/RockPerceptron_TimeSeries'
TS_Module_Config.ENVIRONMENT.DATA_BASE_PATH = '/mnt/Data/Datasets'
TS_Module_Config.ENVIRONMENT.RESULT_BASE_PATH = '/mnt/WinD/pythondata/results/RockPerceptron_TimeSeries'
TS_Module_Config.ENVIRONMENT.MLFLOW_BASE_PATH = '/mnt/Databases'

TS_Module_Config.INFERENCE = CN()
TS_Module_Config.INFERENCE.TS2VEC = CN()
TS_Module_Config.INFERENCE.TS2VEC.WRITER = CN()
TS_Module_Config.INFERENCE.TS2VEC.WRITER.output_dir = ''
TS_Module_Config.INFERENCE.TS2VEC.WRITER.annotation_filename = 'feature_dataset_info.json'
TS_Module_Config.INFERENCE.TS2VEC.WRITER.data_subfld_name = 'feature_data'

tokenizer_module, _ = build_ts2vec_lightning_module(TS_Module_Config)
# tokenizer_module = tokenizer_module.cuda()
# tokenizer_module.eval()
tokenizer_module.load_state_dict(tokenizer_ckpt['state_dict'])

with open("/mnt/Data/Datasets/boring_record_annotated/dataset_info.json", 'r', encoding='utf-8') as f:
    dataset_info = json.load(f)
dataset = ClassifierDataset(dataset_info, "/mnt/Data/Datasets/boring_record_annotated", preload=False)
with open("/mnt/Data/Datasets/boring_record_annotated/feature_dataset_info_D512.json", 'r', encoding='utf-8') as f:
    feature_dataset_info = json.load(f)
feature_dataset = ClassifierDataset(feature_dataset_info, "/mnt/Data/Datasets/boring_record_annotated", preload=False, global_maximum=1.0)

x, padding_mask, attn_mask, label, entry = dataset[0]
x = x.unsqueeze(0).cuda()
padding_mask = torch.zeros((1, x.size(1)), dtype=bool, device='cuda')
attn_mask = attn_mask.unsqueeze(0).cuda()

# features = tokenizer(x)
# features2 = tokenizer_module(x)

f, _, __, ___, f_entry = feature_dataset[0]
f = f.unsqueeze(0).cuda()

# out = perceptron(features, padding_mask, attn_mask)
# f_out = perceptron(f, padding_mask, attn_mask)

datamodule = TimeSeriesDataModule(
    "/mnt/Data/Datasets/boring_record_annotated/dataset_info.json",
    'ts2vec',
    1,
    global_maximum=[10, 4000, 20000, 20],
    shuffle=False,
    preload=False,
)
predict_writer = TokenizedDatasetBuilderCallback(
        output_dir=os.path.join(TS_Module_Config.ENVIRONMENT.DATA_BASE_PATH, TS_Module_Config.INFERENCE.TS2VEC.WRITER.output_dir),
        annotation_filename=TS_Module_Config.INFERENCE.TS2VEC.WRITER.annotation_filename,
        data_subfld_name=TS_Module_Config.INFERENCE.TS2VEC.WRITER.data_subfld_name,
    )
trainer, _ = build_trainer(
    train_node=TS_Module_Config.TRAIN_TS2VEC,
    model_node=TS_Module_Config.MODEL.TOKENIZER,
    env_node=TS_Module_Config.ENVIRONMENT,
    extra_callbacks=[predict_writer]
)
trainer.predict(model=tokenizer_module, datamodule=datamodule, return_predictions=False)



ii = 0
