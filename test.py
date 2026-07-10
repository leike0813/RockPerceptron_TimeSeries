from data.time_series_datamodule import TimeSeriesDataModule
from models.perceptron_modules.rock_perceptron import RockPerceptron
from models.tokenizers.ts2vec import TS2Vec
from models.mask_generators.transformer_mask_generator import MaskGenerator
from lightning_module import RockPerceptron_Lightning_Module
from models.perceptron_modules.tcn import TCNPerceptron
from models.perceptron_modules.bilstm import BiLSTMPerceptron
# from lightning.pytorch.callbacks import ThroughputMonitor
from pytorch_framework.loss_functions import OrderedCrossEntropyLoss
from lightning_module.proxy import build_classifier_loss_function
import torch
from lightning import Trainer
# from lightning.fabric.utilities.throughput import measure_flops
# from utils.metrics import CustomWeightedKappa
from torchmetrics import CohenKappa
from lightning_framework.metrics import CustomWeightedCohenKappa




if __name__ == '__main__':
    # loss_fn = build_loss_function(
    #     num_grade_classes=5, grade_class_numbers=[0, 1, 2, 3, 4],
    #     num_ucs_classes=8, ucs_class_numbers=[25, 57.5, 70, 80, 90, 100, 112.5, 150],
    #     num_kv_classes=5, kv_class_numbers=[0.175, 0.4, 0.5, 0.6, 0.825]
    # )

    def test_train_forward():
        data_path = r"S:\Datasets\tbm5_boring_record"
        # data_path = "/mnt/Data/Datasets/tbm5_boring_record"
        mode = 'classifier'
        batch_size = 2

        datamodule = TimeSeriesDataModule(data_path, mode, batch_size)
        datamodule.setup('fit')
        data_iter = datamodule.train_dataloader()._get_iterator()

        data = next(data_iter)

        ts2vec = TS2Vec(4)
        model = RockPerceptron()
        # model = TCNPerceptron()
        # model = BiLSTMPerceptron()
        feature = ts2vec(data[0])
        out = model(feature, data[1], data[2])

        # model = RockPerceptron_Lightning_Module()
        # out = model(data[0], data[1], data[2])

        loss = loss_fn(out, data[3])

        return loss

    def test_maskgenerator_forward():
        # data_path = r"S:\Datasets\tbm5_boring_record"
        data_path = "/mnt/Data/Datasets/tbm5_boring_record"
        mode = 'mask_generator'
        batch_size = 2

        datamodule = TimeSeriesDataModule(data_path, mode, batch_size)
        datamodule.setup('fit')
        data_iter = datamodule.train_dataloader()._get_iterator()

        data = next(data_iter)

        ts2vec = TS2Vec(4)
        model = MaskGenerator()
        feature = ts2vec(data[0])
        out = model(feature, data[1], data[2])
        merged_mask = model.merge_mask(out[0], out[1], out[2], data[2])

        return out, merged_mask

    def test_inference_forward():
        # data_path = r"S:\Datasets\tbm5_boring_record"
        data_path = "/mnt/Data/Datasets/tbm5_boring_record"
        mode = 'mask_generator'
        batch_size = 1

        datamodule = TimeSeriesDataModule(data_path, mode, batch_size)
        datamodule.setup('fit')
        data_iter = datamodule.train_dataloader()._get_iterator()

        data = next(data_iter)

        model = RockPerceptron_Lightning_Module()
        out = model(data[0], data[1], data[2])

        return out

    def test_train():
        # data_path = r"S:\Datasets\tbm5_boring_record"
        data_path = "/mnt/Data/Datasets/tbm5_boring_record"
        mode = 'classifier'
        batch_size = 8

        datamodule = TimeSeriesDataModule(data_path, mode, batch_size)

        module = RockPerceptron_Lightning_Module(loss_fn=loss_fn, architecture='Transformer')

        # throughput = ThroughputMonitor(
        #     batch_size_fn=lambda batch: batch[0].size(0),
        #     length_fn=lambda batch: batch[0].size(1)
        # )
        # trainer = Trainer(accelerator='gpu', min_epochs=1, max_epochs=50, callbacks=throughput)
        trainer = Trainer(accelerator='gpu', min_epochs=1, max_epochs=50, precision='16')

        datamodule.setup('fit')
        a = datamodule.train_dataloader()
        trainer.fit(model=module, train_dataloaders=datamodule.train_dataloader())

    def calc_throughput(example_length):
        module = RockPerceptron_Lightning_Module(loss_fn=loss_fn).to('cuda')

        def sample_forward():
            batch = torch.randn((1, example_length, 4), device='cuda')
            return module(batch)

        flops = measure_flops(module, sample_forward)

        return flops

    def test_metric():
        custom = CustomWeightedKappa(bin_centers=[0, 1, 2, 3])
        tm = CohenKappa(task='multiclass', num_classes=4, weights='linear')

        pred = torch.tensor([[0.3, 0.5, 0.8, 0.2],
                             [0.7, 0.3, 0.4, 0.1]])
        pred_max = pred.argmax(dim=1)
        target1 = torch.tensor([2, 0])
        target2 = torch.tensor([1, 3])

        custom_metric1 = custom(pred_max, target1)
        custom_metric2 = custom(pred_max, target2)
        tm_metric1 = tm(pred, target1),
        tm_metric2 = tm(pred, target2)

    # def test_custom_metric():
    #     orig_custom = CustomWeightedKappa(bin_centers=[3, 15, 25, 49])
    #     new_custom = CustomWeightedCohenKappa(num_classes=4, weights=[3, 15, 25, 49])
    #
    #     pred = torch.tensor([[0.3, 0.5, 0.8, 0.2],
    #                          [0.7, 0.3, 0.4, 0.1]])
    #     pred_max = pred.argmax(dim=1)
    #     target1 = torch.tensor([2, 0])
    #     target2 = torch.tensor([1, 3])
    #
    #     orig_custom_metric1 = orig_custom(pred_max, target1)
    #     orig_custom_metric2 = orig_custom(pred_max, target2)
    #     new_custom_metric1 = new_custom(pred, target1)
    #     new_custom_metric2 = new_custom(pred, target2)



        # ii = 0








    # out = test_train_forward()
    # out, mask = test_maskgenerator_forward()
    # out = test_inference_forward()
    # test_train()
    # flops = calc_throughput(5000)
    # test_metric()
    # test_custom_metric()

    # from lightning_utilities.core.imports import RequirementCache
    # _SCIPY_AVAILABLE = RequirementCache("scipy")
    # _NUMPY_AVAILABLE = RequirementCache("numpy")


    ii = 0