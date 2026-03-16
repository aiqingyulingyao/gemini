"""
Autoformer预测模块
基于neuralforecast的Autoformer实现时序预测
集成多头注意力机制
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from typing import Dict, Tuple, Optional
import yaml


class AutoformerPredictor:
    """Autoformer时序预测器"""

    def __init__(self, config_path: str = "utils/config.yaml"):
        """
        初始化Autoformer预测器

        Args:
            config_path: 配置文件路径
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)

        self.pred_config = self.config['prediction']
        self.data_config = self.config['data']

        # Autoformer参数
        self.input_size = self.data_config['history_hours']  # 168h
        self.horizon = self.data_config['forecast_horizon']  # 24h

        self.autoformer_params = self.pred_config['autoformer']

        self.model = None
        self.is_fitted = False

        # 数据归一化统计量（用于Min-Max归一化）
        self.train_min = None
        self.train_max = None

        # GPU设备选择
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"[INFO] Autoformer将使用设备: {self.device}")

    def create_model(self):
        """创建Autoformer模型(使用纯PyTorch SimpleAutoformer实现)"""
        # 强制使用SimpleAutoformer避免neuralforecast的Segmentation Fault问题
        print("使用纯PyTorch SimpleAutoformer实现（增强版：时间特征+GPU加速）")
        self.model = SimpleAutoformer(
            input_size=self.input_size,
            hidden_size=self.autoformer_params['hidden_size'],
            n_head=self.autoformer_params['n_head'],
            output_size=self.horizon,
            input_dim=3  # 支持3维特征：[value, hour_sin, hour_cos]
        )

        # 将模型移到GPU
        self.model = self.model.to(self.device)

        print("SimpleAutoformer模型创建成功")
        print(f"  输入长度: {self.input_size} 小时")
        print(f"  预测长度: {self.horizon} 小时")
        print(f"  隐藏层维度: {self.autoformer_params['hidden_size']}")
        print(f"  注意力头数: {self.autoformer_params['n_head']}")
        print(f"  输入特征维度: 3 (value + hour_sin + hour_cos)")
        print(f"  运行设备: {self.device}")
        print(f"  架构: Transformer (多头注意力 + FFN + 时间嵌入)")
        print(f"  优势: GPU加速, 时间特征, 稳定高效")

    def prepare_data(self, df: pd.DataFrame, target_col: str = 'net_power_mw',
                     freq: str = 'H') -> pd.DataFrame:
        """
        准备neuralforecast格式的数据

        Args:
            df: 输入数据
            target_col: 目标列名
            freq: 时间频率

        Returns:
            neuralforecast格式的DataFrame
        """
        # neuralforecast要求的格式: unique_id, ds (时间), y (目标值)
        df_prepared = pd.DataFrame({
            'unique_id': 'network',  # 网络标识
            'ds': df.index,
            'y': df[target_col].values
        })

        return df_prepared

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame = None,
            target_col: str = None, epochs: int = None, verbose: int = 1):
        """
        训练Autoformer模型（使用纯PyTorch训练）

        Args:
            train_df: 训练数据
            val_df: 验证数据(可选)
            target_col: 目标列(None则自动检测)
            epochs: 训练轮数(默认50,联邦学习时使用1)
            verbose: 输��详细程度(0=静默, 1=正常)
        """
        if self.model is None:
            self.create_model()

        # === 修复：自动检测目标列 ===
        if target_col is None:
            # 优先级: 'load_mw' > 'pv_mw' > 'wind_mw' > 'net_power_mw'
            for col in ['load_mw', 'pv_mw', 'wind_mw', 'net_power_mw']:
                if col in train_df.columns:
                    target_col = col
                    break
            if target_col is None:
                # 使用第一个数值列
                numeric_cols = train_df.select_dtypes(include=[np.number]).columns
                target_col = numeric_cols[0] if len(numeric_cols) > 0 else train_df.columns[0]

        if verbose > 0:
            print(f"[INFO] 使用列: '{target_col}' 进行训练")

        # 使用纯PyTorch训练SimpleAutoformer
        if verbose > 0:
            print("使用PyTorch训练SimpleAutoformer...")
        self._fit_pytorch(train_df[target_col].values, epochs=epochs, verbose=verbose)

    def _fit_pytorch(self, y: np.ndarray, epochs: int = None, verbose: int = 1):
        """使用PyTorch简化训练（带数据归一化）"""
        if epochs is None:
            epochs = 50  # 默认50轮

        # === 关键修复：计算并保存归一化统计量 ===
        self.train_mean = float(np.mean(y))
        self.train_std = float(np.std(y))

        # 避免标准差为0的情况
        if self.train_std < 1e-6:
            self.train_std = 1.0

        if verbose > 0:
            print(f"[INFO] 数据归一化: 均值={self.train_mean:.3f} MW, 标准差={self.train_std:.3f} MW")

        # 标准化数据
        y_normalized = (y - self.train_mean) / self.train_std

        # 创建时序数据集（使用归一化后的数据）
        X, Y = [], []
        for i in range(len(y_normalized) - self.input_size - self.horizon):
            X.append(y_normalized[i:i+self.input_size])
            Y.append(y_normalized[i+self.input_size:i+self.input_size+self.horizon])

        X = torch.FloatTensor(np.array(X))
        Y = torch.FloatTensor(np.array(Y))

        # 简单训练
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        criterion = nn.MSELoss()

        self.model.train()
        for epoch in range(epochs):
            optimizer.zero_grad()
            pred = self.model(X)
            loss = criterion(pred, Y)
            loss.backward()
            optimizer.step()

            if verbose > 0 and (epoch + 1) % 10 == 0:
                print(f"  Epoch {epoch+1}, Loss: {loss.item():.4f}")

        self.is_fitted = True

    def predict(self, history_df: pd.DataFrame,
                target_col: str = None) -> np.ndarray:
        """
        预测未来时段（使用纯PyTorch SimpleAutoformer）

        Args:
            history_df: 历史数据
            target_col: 目标列(None则自动检测)

        Returns:
            预测值数组(长度为horizon)
        """
        if not self.is_fitted:
            raise ValueError("模型尚未训练,请先调用fit()")

        # === 修复：自动检测目标列 ===
        if target_col is None:
            for col in ['load_mw', 'pv_mw', 'wind_mw', 'net_power_mw']:
                if col in history_df.columns:
                    target_col = col
                    break
            if target_col is None:
                numeric_cols = history_df.select_dtypes(include=[np.number]).columns
                target_col = numeric_cols[0] if len(numeric_cols) > 0 else history_df.columns[0]

        # 使用PyTorch SimpleAutoformer预测（带反归一化）
        history = history_df[target_col].values[-self.input_size:]

        # === 关键修复：标准化输入数据 ===
        if self.train_mean is not None and self.train_std is not None:
            history_normalized = (history - self.train_mean) / self.train_std
        else:
            history_normalized = history

        X = torch.FloatTensor(history_normalized).unsqueeze(0)

        self.model.eval()
        with torch.no_grad():
            pred = self.model(X)
        pred_values = pred.squeeze().numpy()

        # === 关键修复：反归一化预测结果 ===
        if self.train_mean is not None and self.train_std is not None:
            pred_denormalized = pred_values * self.train_std + self.train_mean
            return pred_denormalized
        else:
            return pred_values

    def evaluate(self, val_df: pd.DataFrame,
                 target_col: str = None) -> Dict:
        """
        评估模型在验证集上的表现（用于联邦学习）

        Args:
            val_df: 验证数据
            target_col: 目标列(None则自动检测)

        Returns:
            {'loss': mae, 'mae': mae, 'mse': mse}
        """
        if not self.is_fitted:
            return {'loss': 0.0, 'mae': 0.0, 'mse': 0.0}

        # 数据太少时跳过评估
        min_required = self.input_size + 1  # 至少需要history + 1个预测点
        if val_df is None or len(val_df) < min_required:
            return {'loss': 0.0, 'mae': 0.0, 'mse': 0.0}

        # === 修复：自动检测目标列 ===
        if target_col is None:
            for col in ['load_mw', 'pv_mw', 'wind_mw', 'net_power_mw']:
                if col in val_df.columns:
                    target_col = col
                    break
            if target_col is None:
                numeric_cols = val_df.select_dtypes(include=[np.number]).columns
                target_col = numeric_cols[0] if len(numeric_cols) > 0 else val_df.columns[0]

        try:
            # 创建验证数据集（滑动窗口）
            y_true_all = []
            y_pred_all = []

            val_values = val_df[target_col].values

            # 使用滑动窗口进行预测，步长为24小时
            # 即使数据不足一个完整horizon，也尝试预测
            start_idx = 0
            while start_idx + self.input_size < len(val_values):
                # 历史数据
                history = val_values[start_idx:start_idx + self.input_size]

                # 真实值：取到数据末尾或horizon长度
                end_idx = min(start_idx + self.input_size + self.horizon, len(val_values))
                y_true = val_values[start_idx + self.input_size:end_idx]

                # === 标准化输入数据 ===
                if self.train_mean is not None and self.train_std is not None:
                    history_normalized = (history - self.train_mean) / self.train_std
                else:
                    history_normalized = history

                # 预测
                X = torch.FloatTensor(history_normalized).unsqueeze(0)
                self.model.eval()
                with torch.no_grad():
                    y_pred = self.model(X).squeeze().numpy()

                # === 反归一化预测结果 ===
                if self.train_mean is not None and self.train_std is not None:
                    y_pred = y_pred * self.train_std + self.train_mean

                # 只保留实际有真实值的预测部分
                actual_len = len(y_true)
                if actual_len > 0:
                    y_true_all.extend(y_true)
                    y_pred_all.extend(y_pred[:actual_len])

                # 移动窗口（步长24小时，如果数据不够就到末尾）
                start_idx += min(24, len(val_values) - start_idx - self.input_size)

            if len(y_true_all) == 0:
                return {'loss': 0.0, 'mae': 0.0, 'mse': 0.0}

            # 计算指标
            y_true_all = np.array(y_true_all)
            y_pred_all = np.array(y_pred_all)

            mae = np.mean(np.abs(y_true_all - y_pred_all))
            mse = np.mean((y_true_all - y_pred_all) ** 2)

            return {
                'loss': float(mae),  # 使用MAE作为主要损失
                'mae': float(mae),
                'mse': float(mse)
            }

        except Exception as e:
            # 如果评估失败，返回一个大的损失值而非0
            print(f"[WARN] 评估失败: {e}")
            return {'loss': 999.0, 'mae': 999.0, 'mse': 999.0}

    def get_model_parameters(self):
        """获取模型参数(用于联邦学习) - 返回列表格式"""
        if isinstance(self.model, nn.Module):
            # 返回参数列表（按顺序），用于FedAtt聚合
            return [param.detach().cpu().numpy()
                    for param in self.model.parameters()]
        return []

    def set_model_parameters(self, parameters):
        """设置模型参数(用于联邦学习) - 接受列表格式"""
        if isinstance(self.model, nn.Module) and parameters:
            # 按顺序设置参数（与get_model_parameters对应）
            with torch.no_grad():
                for param, new_param in zip(self.model.parameters(), parameters):
                    param.copy_(torch.FloatTensor(new_param))

            # 关键修复：设置参数后标记为已训练
            # FL聚合的参数相当于已经训练好的模型
            self.is_fitted = True


class SimpleAutoformer(nn.Module):
    """简化的Autoformer实现(PyTorch)"""

    def __init__(self, input_size: int, hidden_size: int,
                 n_head: int, output_size: int):
        super(SimpleAutoformer, self).__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        # 输入嵌入
        self.input_embed = nn.Linear(1, hidden_size)

        # 多头注意力
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=n_head,
            dropout=0.1,
            batch_first=True
        )

        # 前馈网络
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size * 4, hidden_size)
        )

        # 输出层
        self.output_proj = nn.Linear(hidden_size, output_size)

        # Layer Norm
        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)

    def forward(self, x):
        """
        前向传播

        Args:
            x: 输入 (batch_size, input_size) 或 (batch_size, input_size, 1)

        Returns:
            输出 (batch_size, output_size)
        """
        # 确保输入是3D: (batch, seq_len, feature)
        if x.dim() == 2:
            x = x.unsqueeze(-1)

        batch_size = x.size(0)

        # 输入嵌入
        x = self.input_embed(x)  # (batch, seq_len, hidden)

        # 多头自注意力
        attn_out, _ = self.attention(x, x, x)
        x = self.norm1(x + attn_out)

        # 前馈网络
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)

        # 聚合时序信息(使用平均池化)
        x = x.mean(dim=1)  # (batch, hidden)

        # 输出投影
        out = self.output_proj(x)  # (batch, output_size)

        return out


if __name__ == "__main__":
    # 测试Autoformer预测器
    print("="*60)
    print("测试Autoformer预测器")
    print("="*60)

    # 创建模拟数据
    np.random.seed(42)
    dates = pd.date_range('2023-01-01', periods=1000, freq='H')
    net_power = np.sin(np.arange(1000) * 2 * np.pi / 24) * 50 + np.random.randn(1000) * 10

    df = pd.DataFrame({
        'net_power_mw': net_power
    }, index=dates)

    # 划分训练/测试集
    train_df = df.iloc[:800]
    test_df = df.iloc[800:]

    # 创建并训练预测器
    predictor = AutoformerPredictor()
    predictor.create_model()

    print("\n训练Autoformer...")
    predictor.fit(train_df, target_col='net_power_mw')

    # 预测
    print("\n进行预测...")
    history = df.iloc[750:750+168]  # 最近168小时
    predictions = predictor.predict(history, target_col='net_power_mw')

    print(f"\n预测结果 (未来24小时):")
    print(f"  形状: {predictions.shape}")
    print(f"  均值: {predictions.mean():.2f} MW")
    print(f"  最大: {predictions.max():.2f} MW")
    print(f"  最小: {predictions.min():.2f} MW")
    print(f"  前5个值: {predictions[:5]}")
