import warnings
import argparse
import torch
import time
from lightning.pytorch.utilities.model_summary import summarize
from lightning.pytorch.utilities.model_summary.model_summary import _format_summary_table
from lightning.fabric.utilities.throughput import measure_flops
from config import get_config
from lightning_module import build_lightning_module


def get_model_summary(pl_module, max_depth=1):
    model_summary = summarize(pl_module, max_depth=max_depth)
    summary_data = model_summary._get_summary_data()
    total_parameters = model_summary.total_parameters
    trainable_parameters = model_summary.trainable_parameters
    model_size = model_summary.model_size
    training_modes = model_summary.total_training_modes
    summary_table = _format_summary_table(
        total_parameters,
        trainable_parameters,
        model_size,
        training_modes,
        *summary_data,
    )
    print("\n" + summary_table)


def measure_throughput(forward_fn, num_runs=100, warmup_runs=10):
    """测量模型吞吐量（样本/秒）"""
    # 预热运行
    for _ in range(warmup_runs):
        forward_fn()

    # 确保所有CUDA操作完成
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    # 正式计时
    start_time = time.perf_counter()

    for _ in range(num_runs):
        forward_fn()

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    elapsed_time = time.perf_counter() - start_time

    # 计算吞吐量
    throughput = num_runs / elapsed_time
    return throughput


def parse_option():
    parser = argparse.ArgumentParser('RockPerceptron model evaluation script')
    parser.add_argument('--cfg', type=str, metavar="FILE", help='path to config file', required=True)

    parser.add_argument(
        "--opts",
        help="Modify config options by adding 'KEY VALUE' pairs. ",
        default=None,
        nargs='+',
    )

    # easy config modification
    parser.add_argument('--mode', type=str, default='inference', help='Model mode')
    parser.add_argument('--sequence-length', type=int, default=5000, help='Input sequence to evaluate')
    parser.add_argument('--extra-cfg', type=str, metavar="FILE", nargs='+', help='path to extra config file')
    parser.add_argument('--ignore-warnings', action='store_true',
                        help="whether to ignore warnings during execution")
    parser.add_argument('--max-summary-depth', type=int, default=1, help=('maximum depth of model summary'))
    parser.add_argument('--dim', type=int, help='feature dimension of the model')
    parser.add_argument('--input-dim', type=int, default=4, help='input data dimension')
    parser.add_argument('--num-runs', type=int, default=100, help='Number of runs for throughput measurement')
    parser.add_argument('--warmup-runs', type=int, default=10, help='Number of warmup runs before measurement')


    args, unparsed = parser.parse_known_args()

    arg_mapper = {
        'mode': {'MODEL.MODE': None},
        'dim': {'MODEL.DIM': None},
        'input_dim': {'MODEL.DATA_DIM': None},
    }

    config = get_config(args, arg_mapper)

    if args.extra_cfg is not None:
        try:
            for cfgfile in args.extra_cfg:
                config.merge_from_file(cfgfile)
        except FileNotFoundError:
            print('{cfgfile} does not exist'.format(cfgfile=args.extra_cfg))

    return args, config


def main(args, config, ignore_warnings=False):
    if ignore_warnings:
        warnings.filterwarnings('ignore')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    lightning_module, model_hparams = build_lightning_module(config, passthrough=False)
    lightning_module = lightning_module.to(device)
    get_model_summary(lightning_module, args.max_summary_depth)

    def sample_forward():
        example_input = torch.randn((1, args.sequence_length, args.input_dim)).to(device)
        with torch.inference_mode():
            return lightning_module(example_input)

    flops = measure_flops(lightning_module, sample_forward)
    # if config.MODEL.PERCEPTRON.ARCH == 'LSTM': # measure_flops doesn't count sequence length in forward pass for RNNs
    #     flops *= args.sequence_length
    print('Total GFLOPs: {}'.format(round(flops / 1000000000, 2)))

    # 测量吞吐量
    print("\n===== Throughput Measurement =====")
    print(f"Runs: {args.num_runs} (warmup: {args.warmup_runs})")

    throughput = measure_throughput(
        sample_forward,
        num_runs=args.num_runs,
        warmup_runs=args.warmup_runs
    )

    print(f"Throughput: {throughput:.2f} samples/sec")


if __name__ == '__main__':
    args, config = parse_option()
    main(args, config, args.ignore_warnings)