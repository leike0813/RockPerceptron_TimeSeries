import torch
import torch.nn as nn


class SinCosPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=20000):
        super().__init__()

        # Compute positional encodings
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # Register buffer (won't be updated during backprop)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        """
        Args:
            x: Input tensor of shape [batch_size, seq_len, d_model]
        Returns:
            Output tensor of shape [batch_size, seq_len, d_model]
        """
        return x + self.pe[:, :x.size(1)]


class Time2Vec(nn.Module):
    """
    Time2Vec: 将时间序列映射到高维向量空间
    
    参考论文: Time2Vec: Learning a Vector Representation of Time
    https://arxiv.org/abs/1907.05321
    """
    def __init__(self, input_dim=1, output_dim=64):
        """
        初始化Time2Vec模块
        
        Args:
            input_dim: 输入时间特征的维度，默认为1（标量时间）
            output_dim: 输出向量的维度，默认为64
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        # 第一个维度是线性映射
        self.linear = nn.Linear(input_dim, 1)
        
        # 剩余维度是周期性映射
        self.periodic = nn.Linear(input_dim, output_dim - 1)
        
        # 初始化权重
        self._reset_parameters()
        
    def _reset_parameters(self):
        """初始化模型参数"""
        nn.init.xavier_uniform_(self.linear.weight)
        nn.init.xavier_uniform_(self.periodic.weight)
        nn.init.zeros_(self.linear.bias)
        nn.init.zeros_(self.periodic.bias)
    
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: 输入张量，形状为 [batch_size, seq_len, input_dim]
               或者 [batch_size, seq_len] 如果input_dim=1
               
        Returns:
            输出张量，形状为 [batch_size, seq_len, output_dim]
        """
        # 确保输入形状正确
        if x.dim() == 2 and self.input_dim == 1:
            # 如果输入是[batch_size, seq_len]，增加一个维度
            x = x.unsqueeze(-1)
        
        # 线性部分
        linear_part = self.linear(x)
        
        # 周期性部分（使用正弦激活）
        periodic_part = torch.sin(self.periodic(x))
        
        # 拼接两部分
        return torch.cat([linear_part, periodic_part], dim=-1)


class Time2VecPositionalEncoding(nn.Module):
    """
    结合Time2Vec的位置编码
    
    可以作为Transformer中标准位置编码的替代品
    """
    def __init__(self, d_model, max_len=5000):
        """
        初始化Time2Vec位置编码
        
        Args:
            d_model: 模型的维度
            max_len: 最大序列长度
        """
        super().__init__()
        
        # 使用Time2Vec进行位置编码
        self.time2vec = Time2Vec(input_dim=1, output_dim=d_model)
        
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: 输入张量，形状为 [batch_size, seq_len, d_model]
            
        Returns:
            添加了位置编码的张量，形状为 [batch_size, seq_len, d_model]
        """
        batch_size, seq_len, _ = x.shape
        
        # 创建位置索引
        positions = torch.arange(0, seq_len, dtype=torch.float, device=x.device)
        positions = positions.unsqueeze(0).repeat(batch_size, 1).unsqueeze(-1)
        
        # 应用Time2Vec
        pos_encoding = self.time2vec(positions)
        
        # 添加到输入
        return x + pos_encoding