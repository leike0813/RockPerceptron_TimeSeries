import torch
from pytorch_framework.loss_functions import build_lossfunc
from pytorch_framework.loss_functions.utils import gaussian_one_hot


def build_classifier_loss_function(node):
    def mix_loss_function(output, target):
        grade_label = target[:, 0]
        ucs_label = target[:, 1]
        kv_label = target[:, 2]
        output1, output2, output3 = torch.split(output, output_classes, dim=-1)

        return weight[0] * grade_loss_func(output1, grade_label)\
            + weight[1] * ucs_loss_func(output2, ucs_label)\
            + weight[2] * kv_loss_func(output3, kv_label)

    output_classes = node.OUTPUT_CLASSES
    weight = node.WEIGHT

    hparams = {}

    grade_loss_func, _, hparams_grade = build_lossfunc(node.GRADE)
    ucs_loss_func, _, hparams_ucs = build_lossfunc(node.UCS)
    kv_loss_func, _, hparams_kv = build_lossfunc(node.KV)

    hparams.update(hparams_grade)
    hparams.update(hparams_ucs)
    hparams.update(hparams_kv)

    return mix_loss_function, hparams


def build_mask_generator_loss_function(node):
    def mix_loss_function(output, target, padding_mask):
        start_logits, end_logits, mask_logits = torch.split(output, 1, dim=-1)
        start_logits = start_logits.squeeze(-1)  # [batch_size, seq_len]
        end_logits = end_logits.squeeze(-1)  # [batch_size, seq_len]
        mask_logits = mask_logits.squeeze(-1)  # [batch_size, seq_len]

        start_indices, end_indices, abnormal_masks = target

        inv_padding_mask = ~padding_mask

        seq_lengths = inv_padding_mask.sum(dim=1)
        max_seq_len = output.shape[1]
        start_targets = gaussian_one_hot(start_indices, num_classes=max_seq_len, sigma=start_smoothing_sigma)
        end_targets = gaussian_one_hot(end_indices, num_classes=max_seq_len, sigma=end_smoothing_sigma)
        start_targets = start_targets * inv_padding_mask.float()
        end_targets = end_targets * inv_padding_mask.float()

        return weight[0] * (
                start_loss_func_bce(start_logits, start_targets)
                + start_loss_func_pos(start_logits, start_indices, seq_lengths)
        ) + weight[1] * (
            end_loss_func_bce(end_logits, end_targets)
            + end_loss_func_pos(end_logits, end_indices, seq_lengths)
        ) + weight[2] * mask_loss_func(mask_logits, abnormal_masks)

    weight = node.WEIGHT
    start_smoothing_sigma = node.START.SMOOTH_SIGMA
    end_smoothing_sigma = node.END.SMOOTH_SIGMA

    hparams = {}

    start_loss_func_bce, _, hparams_start_bce = build_lossfunc(node.START.BCE)
    start_loss_func_pos, _, hparams_start_pos = build_lossfunc(node.START.POS)
    end_loss_func_bce, _, hparams_end_bce = build_lossfunc(node.END.BCE)
    end_loss_func_pos, _, hparams_end_pos = build_lossfunc(node.END.POS)
    mask_loss_func, _, hparams_mask = build_lossfunc(node.MASK)

    hparams.update(hparams_start_bce)
    hparams.update(hparams_start_pos)
    hparams.update(hparams_end_bce)
    hparams.update(hparams_end_pos)
    hparams.update(hparams_mask)

    return mix_loss_function, hparams



