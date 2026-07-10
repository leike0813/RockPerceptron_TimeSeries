import torch
import torch.nn as nn
import lightning as L
from ..auxiliary_modules.positional_encoding import Time2VecPositionalEncoding, SinCosPositionalEncoding

class MaskGenerator(L.LightningModule):
    INPUT_TYPE = 'feature'


    def __init__(self, feature_dim=512, num_heads=8, num_layers=4, mlp_ratio=4., positional_encoding='Time2Vec'):
        """
        初始化MaskGenerator

        Args:
            feature_dim: 输入特征维度
            num_heads: 注意力头数量
            num_layers: Transformer编码器层数
            hidden_dim: 前馈网络隐藏层维度
        """
        super(MaskGenerator, self).__init__()

        self.num_heads = num_heads

        if positional_encoding == 'Time2Vec':
            self.positional_encoder = Time2VecPositionalEncoding(feature_dim)
        elif positional_encoding == 'SinCos':
            self.positional_encoder = SinCosPositionalEncoding(feature_dim)
        else:
            self.positional_encoder = nn.Identity()

        # Transformer编码器层
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feature_dim,
            nhead=num_heads,
            dim_feedforward=int(feature_dim * mlp_ratio),
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        # 1维卷积层，将特征维度转换为3
        self.conv1d = nn.Conv1d(
            in_channels=feature_dim,
            out_channels=3,
            kernel_size=1
        )

    def forward_mask(self, x, padding_mask=None, native_attention_mask=None):
        output_logits = self(x, padding_mask, native_attention_mask)
        return self.merge_mask(output_logits, native_attention_mask)


    def forward(self, x, padding_mask=None, native_attention_mask=None):
        """
        前向传播

        Args:
            x: 输入特征图 [batch_size, seq_len, input_dim]
            padding_mask: 填充掩码 [batch_size, seq_len]
            native_attention_mask: 注意力掩码（向量形式） [batch_size, seq_len]

        Returns:
            torch.Tensor: [batch_size, seq_len, 3]
            - [0]: 开始位置logits
            - [1]: 结束位置logits
            - [2]: mask logits
        """
        attention_mask = None
        if native_attention_mask is not None:
            attention_mask = native_attention_mask.unsqueeze(1).expand(-1, x.size(1), -1) # [batch_size, seq_len, seq_len]
            attention_mask = attention_mask.repeat_interleave(self.num_heads, dim=0)

        x = self.positional_encoder(x)

        x = self.transformer_encoder(
            x,
            src_key_padding_mask=padding_mask,
            mask=attention_mask
        )

        # 转换维度并应用1维卷积 [batch_size, seq_len, input_dim] -> [batch_size, input_dim, seq_len]
        x = x.transpose(1, 2)
        x = self.conv1d(x)  # [batch_size, 3, seq_len]
        
        # 转回原始维度顺序 [batch_size, 3, seq_len] -> [batch_size, seq_len, 3]
        x = x.transpose(1, 2)

        # 将padding_mask对应部分的logits置为较大负值，避免对模型预测造成影响
        if padding_mask is not None:
            x = x.masked_fill(padding_mask.unsqueeze(-1), -100)

        return x

    @staticmethod
    def merge_mask(output_logits, native_attention_mask=None):
        """
        :param start_logits: [batch_size, seq_len]
        :param end_logits: [batch_size, seq_len]
        :param mask_logits: [batch_size, seq_len]
        :param native_attention_mask: [batch_size, seq_len]
        :return: merged_mask: [batch_size, seq_len]
        """
        # 分离三个输出通道
        start_logits, end_logits, mask_logits = torch.split(output_logits, 1, dim=-1)
        start_logits = start_logits.squeeze(-1)  # [batch_size, seq_len]
        end_logits = end_logits.squeeze(-1)  # [batch_size, seq_len]
        mask_logits = mask_logits.squeeze(-1)  # [batch_size, seq_len]

        if native_attention_mask is not None:
            mask = native_attention_mask
        else:
            mask = torch.zeros_like(start_logits, dtype=bool)

        mask |= mask_logits > 0

        for i in range(mask_logits.size(0)):
            mask[i, :torch.argmax(start_logits[i]).item() + 1] = True
            mask[i, torch.argmax(end_logits[i]).item():] = True

        return mask


class MaskGenerator_PassThrough(L.LightningModule):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.param = nn.Parameter(torch.tensor(1.0))

    def forward(self, x, padding_mask=None, native_attention_mask=None):
        x = nn.functional.adaptive_avg_pool1d(x, 3)
        x_flatten = x.flatten()
        x_flatten[0] = x_flatten[0] + self.param
        return x