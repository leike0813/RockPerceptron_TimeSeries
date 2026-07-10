import cv2
import json
from pathlib import Path
import torch
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from typing import Optional
from matplotlib.offsetbox import OffsetImage, AnnotationBbox

from data.time_series_dataset import TS2VecDataset_Filtered, MaskGeneratorDataset
from data.time_series_datamodule import TimeSeriesDataModule
from models.tokenizers.ts2vec import TS2Vec
from lightning_framework.utils import search_checkpoint
from pytorch_framework.utils import remove_prefix, extract_state_dict_with_prefix


# data_path = Path(r"S:\Datasets\boring_record_orig")
# with open(data_path / "dataset_info.json", 'r', encoding='utf-8') as f:
#     dataset_info = json.load(f)

# dataset = TS2VecDataset_Test(dataset_info, data_path, [1000, 2000], 200, preload=False)
# model = TS2Vec(4, 256, 128, 10)
# del model._net
# ckpt_path = search_checkpoint(r'P:\mlflow\0cd166689f974395a06d1293bed4911d')
# ckpt = torch.load(ckpt_path)
# state_dict = extract_state_dict_with_prefix(remove_prefix(ckpt['state_dict'], prefix='model'), prefix='net')
# model.load_state_dict(state_dict)


# orig_data = dataset[0].unsqueeze(0)
# torch.save(orig_data, 'test_orig_data.pt')
# orig_data = torch.load('test_orig_data.pt')

# feature = model(orig_data)
# torch.save(feature, 'test_feature.pt')
# feature = torch.load('test_feature.pt')


# class TS_Featuremap_Visualizer:
#     colormap = cv2.COLORMAP_VIRIDIS
#     data_dim = 4
#     data_linewidth = 0.3
#     data_alpha = 0.7
#     data_color_list = [
#         'xkcd:yellow',
#         'xkcd:orangered',
#         'xkcd:fuchsia',
#         'xkcd:magenta',
#     ]
#
#     def __init__(self, basefld, figsize=(16 / 2.54, 10 / 2.54), dpi=300, block_size=16, colormap=None):
#         self.basefld = Path(basefld)
#         self.figsize = figsize
#         self.dpi = dpi
#         self.pixel_shape = (int(figsize[1] * dpi), int(figsize[0] * dpi))
#         self.block_size = block_size
#         if colormap is not None:
#             self.colormap = getattr(cv2, colormap, self.colormap)
#
#     def __call__(self, features, orig_datas=None):
#         assert isinstance(features[0], torch.Tensor)
#         assert features[0].dim() == 2
#         if orig_datas is not None:
#             assert len(feature) == len(orig_datas) # same batch size
#         else:
#             orig_datas = [None for _ in range(len(feature))]
#         for i in range(len(feature)):
#             feature_img = self.draw_feature(features[i])
#             fig = self.draw_figure(feature_img, orig_datas[i])
#             self.save_figure(fig, i)
#
#     def draw_feature(self, feature: torch.Tensor) -> np.ndarray:
#         feature_numpy = feature.detach().permute(1, 0).numpy()
#         f_dim = feature_numpy.shape[0]
#         f_length = feature_numpy.shape[1]
#         f_max = feature_numpy.max()
#         f_min = feature_numpy.min()
#
#         aspect_ratio = 1.6 * f_dim / f_length
#
#         img = (feature_numpy - f_min) / (f_max - f_min)
#         img = (img * 255).astype(np.uint8)
#         img = np.repeat(np.repeat(img, self.block_size, axis=0), int(self.block_size * aspect_ratio), axis=1)
#         img = cv2.applyColorMap(img, self.colormap)
#         img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
#         img = cv2.resize(img, (self.pixel_shape[1], self.pixel_shape[0]))
#
#         return img
#
#     def draw_figure(self, feature_img: np.ndarray, orig_data: Optional[torch.Tensor] = None) -> matplotlib.figure.Figure:
#         fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
#         ax.set_axis_off()
#         ax.set_position([0, 0, 1, 1])
#         ax.set_xmargin(0)
#         ax.set_ymargin(0)
#
#         if orig_data is not None:
#             orig_data_numpy = orig_data.permute(1, 0).numpy()
#             extent = [0, orig_data.shape[0], 0, orig_data.max()]
#             x = np.arange(orig_data_numpy.shape[1])
#             for i in range(self.data_dim):
#                 ax.plot(x, orig_data_numpy[i], lw=self.data_linewidth, alpha=self.data_alpha, c=self.data_color_list[i])
#         else:
#             extent = [0, 1, 0, 1]
#
#         ax.imshow(
#             feature_img,
#             extent=extent,
#             origin='upper',
#             aspect='auto',
#             zorder=-10
#         )
#
#         return fig
#
#     def save_figure(self, fig: matplotlib.figure.Figure, i: int):
#         with open(self.basefld / f'{i}.png', 'wb') as f:
#             fig.savefig(f)
#
#
# plotter = TS_Featuremap_Visualizer('')
# plotter(feature, orig_data)


# def plot_feature(feature, block_size=16, colormap=cv2.COLORMAP_VIRIDIS):
#     feature_numpy = feature.permute(1, 0).numpy()
#     f_dim = feature_numpy.shape[0]
#     f_length = feature_numpy.shape[1]
#     f_max = feature_numpy.max()
#     f_min = feature_numpy.min()
#
#     aspect_ratio = 1.6 * f_dim / f_length
#
#     img = (feature_numpy - f_min) / (f_max - f_min)
#     img = (img * 255).astype(np.uint8)
#     img = np.repeat(np.repeat(img, block_size, axis=0), int(block_size * aspect_ratio), axis=1)
#     img = cv2.applyColorMap(img, colormap)
#     img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
#     img = cv2.resize(img, (int(16 * 300 / 2.54), int(10 * 300 / 2.54)))
#
#     return img

# fig = plot_orig_data(orig_data.squeeze(0))
# img = plot_feature(feature.squeeze(0).detach())

# imagebox = OffsetImage(img, zoom=1)
# ab = AnnotationBbox(
#     imagebox,
#     (0.5, 0.5),
#     xycoords='axes fraction',
#     frameon=False,
#     box_alignment=(0.5, 0.5),
#     zorder=-10
# )

# ax = fig.get_axes()[0]
# # ax.add_artist(ab)
# ax.imshow(
#     img,
#     extent=[0, orig_data.shape[1], 0, orig_data.max()],
#     origin='upper',
#     aspect='auto',
#     zorder=-10
# )

# fig, ax = plt.subplots(figsize=(16 / 2.54, 10 / 2.54), dpi=300)
# ax.set_axis_off()
# ax.set_position([0, 0, 1, 1])
# ax.set_xmargin(0)
# ax.set_ymargin(0)
# ax.imshow(
#     img,
#     extent=[0, 1, 0, 1],
#     origin='upper',
#     aspect='auto',
#     zorder=-10
# )
# fig.show()


class TS_Mask_Visualizer:
    data_dim = 4
    data_linewidth = 0.5
    data_alpha = 1.0
    data_color_list = [
        '#0C5DA5',
        '#00B945',
        '#FF9500',
        '#FF2C00',
    ]

    def __init__(self, basefld, figsize=(8 / 2.54, 5 / 2.54), dpi=300):
        self.basefld = Path(basefld)
        self.figsize = figsize
        self.dpi = dpi
        self.pixel_shape = (int(figsize[1] * dpi), int(figsize[0] * dpi))

    def __call__(self, batch, batch_output, padding_mask=None):
        assert batch[0].dim() == batch_output[0].dim() == 2
        assert len(batch) == len(batch_output) == len(padding_mask)# same batch size

        for i in range(len(batch)):
            start_index, end_index, mask = self.process_mask(batch_output[i])
            if padding_mask is not None:
                act_length = (~padding_mask[i]).sum().item()
                orig_data = batch[i, :act_length, :]
                mask = mask[:act_length]
            else:
                orig_data = batch[i]
            fig = self.draw_figure(orig_data, start_index, end_index, mask)
            self.save_figure(fig, i)

    def process_mask(self, output_logits: torch.Tensor) -> tuple:
        start_index = torch.argmax(output_logits[:, 0]).item()
        end_index = torch.argmax(output_logits[:, 1]).item()
        mask = output_logits[:, 2] > 0

        return start_index, end_index, mask

    def draw_figure(self, orig_data: torch.Tensor, start_index, end_index, mask) -> matplotlib.figure.Figure:
        fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        ax.set_axis_off()
        ax.set_position([0, 0, 1, 1])
        ax.set_xmargin(0)
        ax.set_ymargin(0)

        orig_data_numpy = orig_data.permute(1, 0).numpy()
        x = np.arange(orig_data_numpy.shape[1])
        for i in range(self.data_dim):
            ax.plot(x, orig_data_numpy[i], lw=self.data_linewidth, alpha=self.data_alpha, c=self.data_color_list[i])

        # 绘制start_index和end_index对应位置的竖线
        ax.axvline(x=start_index, color='xkcd:purple', linewidth=1.5, alpha=0.8)  # 蓝色竖线表示起点
        ax.axvline(x=end_index, color='xkcd:purple', linewidth=1.5, alpha=0.8)    # 红色竖线表示终点

        # 在mask为True的部位绘制半透明灰色前景
        mask_numpy = mask.numpy()
        for i in range(len(mask_numpy)):
            if mask_numpy[i]:
                ax.axvspan(i-0.5, i+0.5, color='gray', alpha=0.3)

        return fig

    def save_figure(self, fig: matplotlib.figure.Figure, i: int):
        with open(self.basefld / f'{i}.png', 'wb') as f:
            fig.savefig(f)

data_path = Path(r"S:\Datasets\boring_record_annotated")
# with open(data_path / "dataset_info.json", 'r', encoding='utf-8') as f:
#     dataset_info = json.load(f)

datamodule = TimeSeriesDataModule(data_path, mode='mask_generator', batch_size=4, preload=False)
datamodule.setup('fit')
dataloader = datamodule.train_dataloader()

batch = next(dataloader._get_iterator())

plotter = TS_Mask_Visualizer('')




ii = 0