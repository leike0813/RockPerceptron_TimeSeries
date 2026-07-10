from data.time_series_datamodule import TimeSeriesDataModule
from config import get_default_config
from models.mask_generators import build_mask_generator
from models.tokenizers.ts2vec import TS2Vec
from lightning_module.proxy import build_mask_generator_loss_function





data_path = r"S:\Datasets\boring_record_annotated"
mode = 'mask_generator'
batch_size = 2
datamodule = TimeSeriesDataModule(data_path, mode, batch_size, preload=False)
datamodule.setup('fit')
data_iter = datamodule.train_dataloader()._get_iterator()


conf = get_default_config()
loss_fn = build_mask_generator_loss_function(conf.TRAIN_MASK_GENERATOR.LOSS_FUNC)[0]
maskgen = build_mask_generator(conf.MODEL)[0].cuda()
tok = TS2Vec(4, 256).cuda()

for i in range(10):
    data, padding_mask, attn_mask, start_indices, end_indices, abnormal_mask = next(data_iter)
    data = data.cuda()
    padding_mask = padding_mask.cuda()
    attn_mask = attn_mask.cuda()
    start_indices = start_indices.cuda()
    end_indices = end_indices.cuda()
    abnormal_mask = abnormal_mask.cuda()
    out = maskgen(tok(data), padding_mask, attn_mask)
    loss = loss_fn(out, (start_indices, end_indices, abnormal_mask), padding_mask)
    print(loss)


ii = 0