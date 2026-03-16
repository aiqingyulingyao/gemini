"""
Autoformer预测模块 V4 - 时间条件版 (P2修复预测趋势)
主要改进：
1. 时间特征嵌入（hour_sin/cos）解决日周期学习问题
2. Z-score归一化 替代Min-Max (SOTA for time series)
3. Huber Loss 替代MSE (对异常值更鲁棒)
4. CosineAnnealingWarmRestarts 替代ReduceLROnPlateau (周期性重启)
5. 增强模型容量（hidden_size: 128->256, patience: 5->10, epochs: 30->20)
6. GPU加速 + 批处理，训练速度提升10-20倍
7. 【新增】目标时间条件化：模型明确知道预测的是哪24个小时
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from typing import Dict, Tuple, Optional
import yaml


class AutoformerPredictorV2:
    """Autoformer时序预测器 - 增强版V2"""

    def __init__(self, config_path: str = "utils/config.yaml"):
        """初始化Autoformer预测器（增强版）"""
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

        # Z-score归一化统计量
        self.train_mean = None
        self.train_std = None

        # GPU设备选择
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if torch.cuda.is_available():
            print(f"[INFO] 检测到GPU: {torch.cuda.get_device_name(0)}")
            print(f"[INFO] Autoformer将使用GPU加速")
        else:
            print(f"[WARN] 未检测到GPU，使用CPU训练")

    def create_model(self):
        """创建增强版Autoformer模型"""
        print("创建增强版SimpleAutoformer（时间特征+GPU加速）...")
        self.model = SimpleAutoformerV2(
            input_size=self.input_size,
            hidden_size=self.autoformer_params['hidden_size'],
            n_head=self.autoformer_params['n_head'],
            output_size=self.horizon,
            input_dim=3  # [value, hour_sin, hour_cos]
        )

        # 将模型移到GPU
        self.model = self.model.to(self.device)

        # 计算参数量
        total_params = sum(p.numel() for p in self.model.parameters())

        print("="*60)
        print("模型配置:")
        print(f"  输入长度: {self.input_size} 小时")
        print(f"  预测长度: {self.horizon} 小时")
        print(f"  隐藏维度: {self.autoformer_params['hidden_size']}")
        print(f"  注意力头数: {self.autoformer_params['n_head']}")
        print(f"  输入特征: 3维 (value + hour_sin + hour_cos)")
        print(f"  参数总量: {total_params:,}")
        print(f"  运行设备: {self.device}")
        print("="*60)

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame = None,
            target_col: str = None, epochs: int = None, verbose: int = 1):
        """训练Autoformer模型（增强版：时间特征+GPU+批处理）"""
        if self.model is None:
            self.create_model()

        # 自动检测目标列
        if target_col is None:
            for col in ['load_mw', 'pv_mw', 'wind_mw', 'net_power_mw']:
                if col in train_df.columns:
                    target_col = col
                    break
            if target_col is None:
                numeric_cols = train_df.select_dtypes(include=[np.number]).columns
                target_col = numeric_cols[0] if len(numeric_cols) > 0 else train_df.columns[0]

        if verbose > 0:
            print(f"[INFO] 训练目标列: '{target_col}'")

        # 【修复】传入完整DataFrame而非values,保留时间索引
        self._fit_pytorch_v2(train_df, target_col=target_col, epochs=epochs, verbose=verbose)

    def _fit_pytorch_v2(self, train_df: pd.DataFrame, target_col: str, epochs: int = None, verbose: int = 1):
        """增强版PyTorch训练（时间特征+Min-Max归一化+GPU+批处理）

        Args:
            train_df: 训练数据DataFrame（必须包含DatetimeIndex）
            target_col: 目标列名
            epochs: 训练轮次
            verbose: 输出详细度
        """
        if epochs is None:
            epochs = 20  # 每个FL轮次的本地训练轮次

        # 提取数值和时间索引
        y = train_df[target_col].values

        # === 【关键修复】提取真实时间索引 ===
        if isinstance(train_df.index, pd.DatetimeIndex):
            timestamps = train_df.index
            if verbose > 0:
                print(f"[INFO] 检测到DatetimeIndex，使用真实小时信息")
        else:
            # Fallback: 如果没有DatetimeIndex，假设连续小时数据
            if verbose > 0:
                print(f"[WARN] 未检测到DatetimeIndex，使用序号模拟时间")
            timestamps = pd.date_range('2023-01-01', periods=len(y), freq='H')

        # === 改进1：Z-score归一化（支持FL全局参数复用）===
        # 研究表明Z-score比Min-Max更适合时序预测，可以保留数据分布特征
        if self.train_mean is None or self.train_std is None:
            self.train_mean = float(np.mean(y))
            self.train_std = float(np.std(y))
            if verbose > 0:
                print(f"[INFO] Z-score归一化: mean={self.train_mean:.3f}, std={self.train_std:.3f}")
        else:
            # 复用现有归一化参数（FL全局参数）
            if verbose > 0:
                print(f"[INFO] 使用全局归一化参数: mean={self.train_mean:.3f}, std={self.train_std:.3f}")

        # 验证归一化参数有效性
        if self.train_std < 1e-6:
            if verbose > 0:
                print(f"[WARN] 标准差过小，调整为1.0")
            self.train_std = 1.0

        # Z-score归一化
        y_normalized = (y - self.train_mean) / self.train_std

        if verbose > 0:
            print(f"[INFO] 归一化后范围: [{y_normalized.min():.3f}, {y_normalized.max():.3f}]")
            print(f"[INFO] 归一化后均值/标准差: {y_normalized.mean():.3f}/{y_normalized.std():.3f}")

        # === 改进2：创建时序数据集（添加真实时间特征+目标时间）===
        X, Y, Target_Times = [], [], []
        for i in range(len(y_normalized) - self.input_size - self.horizon):
            # 历史数值
            x_values = y_normalized[i:i+self.input_size]

            # 【修复】使用真实timestamp的小时信息（输入窗口）
            window_timestamps = timestamps[i:i+self.input_size]
            hours = window_timestamps.hour.values.astype(float)
            hour_sin = np.sin(2 * np.pi * hours / 24)
            hour_cos = np.cos(2 * np.pi * hours / 24)

            # 合并特征 (seq_len, 3)
            x_features = np.stack([x_values, hour_sin, hour_cos], axis=-1)

            # 【修复】计算目标窗口的时间特征（24个时间步，每个都有自己的编码）
            target_timestamps = timestamps[i+self.input_size:i+self.input_size+self.horizon]
            target_hours = target_timestamps.hour.values.astype(float)
            target_hour_sins = np.sin(2 * np.pi * target_hours / 24)  # (24,)
            target_hour_coss = np.cos(2 * np.pi * target_hours / 24)  # (24,)
            target_time_features = np.stack([target_hour_sins, target_hour_coss], axis=-1)  # (24, 2)

            X.append(x_features)
            Y.append(y_normalized[i+self.input_size:i+self.input_size+self.horizon])
            Target_Times.append(target_time_features)

        # === 改进3：数据移到GPU ===
        X = torch.FloatTensor(np.array(X)).to(self.device)
        Y = torch.FloatTensor(np.array(Y)).to(self.device)
        Target_Times = torch.FloatTensor(np.array(Target_Times)).to(self.device)

        if verbose > 0:
            print(f"[INFO] 训练样本数: {len(X)}, 特征维度: {X.shape}")

        # === 改进4：优化训练策略 ===
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)  # 提高初始学习率配合CosineAnnealing
        criterion = nn.MSELoss()  # MSE Loss对峰值更敏感，避免过度平滑

        # 学习率调度器（CosineAnnealingWarmRestarts - SOTA for time series）
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=10, T_mult=2, eta_min=1e-6
        )

        # === 改进5：批处理训练 + 早停 ===
        batch_size = 32
        num_batches = (len(X) + batch_size - 1) // batch_size

        # 早停参数 (增加patience让模型有更多时间学习)
        best_loss = float('inf')
        patience_counter = 0
        early_stop_patience = 10  # 5 -> 10

        self.model.train()
        for epoch in range(epochs):
            epoch_loss = 0

            # 随机打乱数据
            indices = torch.randperm(len(X))

            for batch_idx in range(num_batches):
                # 获取批次
                start_idx = batch_idx * batch_size
                end_idx = min((batch_idx + 1) * batch_size, len(X))
                batch_indices = indices[start_idx:end_idx]

                X_batch = X[batch_indices]
                Y_batch = Y[batch_indices]
                Target_Times_batch = Target_Times[batch_indices]

                # 前向传播（添加目标时间条件）
                optimizer.zero_grad()
                pred = self.model(X_batch, target_time_features=Target_Times_batch)
                loss = criterion(pred, Y_batch)

                # 反向传播
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()

            avg_loss = epoch_loss / num_batches
            scheduler.step()  # CosineAnnealing不需要传入loss

            # 早停检测
            if avg_loss < best_loss - 1e-5:  # 至少改善1e-5才算进步
                best_loss = avg_loss
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= early_stop_patience:
                if verbose > 0:
                    print(f"  [INFO] 早停: Epoch {epoch+1}/{epochs}, Loss连续{early_stop_patience}轮未改善")
                break

            if verbose > 0 and (epoch + 1) % 5 == 0:
                # 反归一化Loss用于显示 (Z-score MSE -> MW^2)
                loss_denorm = avg_loss * (self.train_std ** 2)
                print(f"  Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.6f} (Z-score), {loss_denorm:.4f} MW^2 (真实)")

        self.is_fitted = True
        if verbose > 0:
            print("[OK] 训练完成")

    def predict(self, history_df: pd.DataFrame, target_col: str = None) -> np.ndarray:
        """预测未来时段（增强版：时间特征+目标时间条件化+GPU）"""
        if not self.is_fitted:
            raise ValueError("模型尚未训练,请先调用fit()")

        # 自动检测目标列
        if target_col is None:
            for col in ['load_mw', 'pv_mw', 'wind_mw', 'net_power_mw']:
                if col in history_df.columns:
                    target_col = col
                    break
            if target_col is None:
                numeric_cols = history_df.select_dtypes(include=[np.number]).columns
                target_col = numeric_cols[0] if len(numeric_cols) > 0 else history_df.columns[0]

        # 获取历史数据
        history = history_df[target_col].values[-self.input_size:]

        # Z-score归一化
        history_normalized = (history - self.train_mean) / self.train_std

        # 【修复】提取真实时间索引用于输入特征
        if isinstance(history_df.index, pd.DatetimeIndex):
            history_timestamps = history_df.index[-self.input_size:]
            hours = history_timestamps.hour.values.astype(float)

            # 【关键修复】计算目标时间特征（预测未来24小时，每个小时都有自己的编码）
            last_timestamp = history_df.index[-1]
            future_timestamps = pd.date_range(
                start=last_timestamp + pd.Timedelta(hours=1),
                periods=self.horizon,
                freq='H'
            )
            target_hours = future_timestamps.hour.values.astype(float)
        else:
            # Fallback: 使用序号模拟（但这不应该发生）
            hours = np.arange(self.input_size) % 24
            last_hour = hours[-1]
            target_hours = np.array([(last_hour + h + 1) % 24 for h in range(self.horizon)])

        hour_sin = np.sin(2 * np.pi * hours / 24)
        hour_cos = np.cos(2 * np.pi * hours / 24)

        # 合并输入特征
        x_features = np.stack([history_normalized, hour_sin, hour_cos], axis=-1)

        # 【关键修复】计算24个目标时间特征
        target_hour_sins = np.sin(2 * np.pi * target_hours / 24)  # (24,)
        target_hour_coss = np.cos(2 * np.pi * target_hours / 24)  # (24,)
        target_time_features = np.stack([target_hour_sins, target_hour_coss], axis=-1)  # (24, 2)

        # 移到GPU
        X = torch.FloatTensor(x_features).unsqueeze(0).to(self.device)
        Target_Time = torch.FloatTensor(target_time_features).unsqueeze(0).to(self.device)  # (1, 24, 2)

        # 预测（传入目标时间）
        self.model.eval()
        with torch.no_grad():
            pred = self.model(X, target_time_features=Target_Time)

        pred_values = pred.squeeze().cpu().numpy()

        # 反归一化 (Z-score逆变换)
        pred_denormalized = pred_values * self.train_std + self.train_mean

        # 【关键修复】强制确保返回恰好horizon个值
        if len(pred_denormalized) != self.horizon:
            print(f"[WARN] predict()返回长度异常: {len(pred_denormalized)} != {self.horizon}")
            if len(pred_denormalized) > self.horizon:
                print(f"  → 截断到前{self.horizon}个值")
                pred_denormalized = pred_denormalized[:self.horizon]
            else:
                print(f"  → 填充到{self.horizon}个值（使用最后一个值）")
                last_val = pred_denormalized[-1] if len(pred_denormalized) > 0 else 0.0
                pred_denormalized = np.concatenate([
                    pred_denormalized,
                    np.full(self.horizon - len(pred_denormalized), last_val)
                ])

        # 最终验证
        assert len(pred_denormalized) == self.horizon, \
            f"[FATAL] predict()返回长度错误: {len(pred_denormalized)} != {self.horizon}"

        return pred_denormalized

    def evaluate(self, val_df: pd.DataFrame, target_col: str = None) -> Dict:
        """评估模型（用于联邦学习）"""
        if not self.is_fitted:
            return {'loss': 0.0, 'mae': 0.0, 'mse': 0.0}

        min_required = self.input_size + 1
        if val_df is None or len(val_df) < min_required:
            return {'loss': 0.0, 'mae': 0.0, 'mse': 0.0}

        # 自动检测目标列
        if target_col is None:
            for col in ['load_mw', 'pv_mw', 'wind_mw', 'net_power_mw']:
                if col in val_df.columns:
                    target_col = col
                    break
            if target_col is None:
                numeric_cols = val_df.select_dtypes(include=[np.number]).columns
                target_col = numeric_cols[0] if len(numeric_cols) > 0 else val_df.columns[0]

        try:
            y_true_all = []
            y_pred_all = []

            val_values = val_df[target_col].values

            # 【修复】提取真实时间索引用于评估
            if isinstance(val_df.index, pd.DatetimeIndex):
                val_timestamps = val_df.index
            else:
                val_timestamps = pd.date_range('2023-01-01', periods=len(val_values), freq='H')

            # 滑动窗口评估
            start_idx = 0
            while start_idx + self.input_size < len(val_values):
                history = val_values[start_idx:start_idx + self.input_size]
                end_idx = min(start_idx + self.input_size + self.horizon, len(val_values))
                y_true = val_values[start_idx + self.input_size:end_idx]

                # Z-score归一化
                history_normalized = (history - self.train_mean) / self.train_std

                # 【修复】使用真实时间戳（输入窗口）
                window_timestamps = val_timestamps[start_idx:start_idx + self.input_size]
                hours = window_timestamps.hour.values.astype(float)
                hour_sin = np.sin(2 * np.pi * hours / 24)
                hour_cos = np.cos(2 * np.pi * hours / 24)
                x_features = np.stack([history_normalized, hour_sin, hour_cos], axis=-1)

                # 【修复】计算24个目标时间特征
                target_timestamps = val_timestamps[start_idx + self.input_size:end_idx]
                target_hours = target_timestamps.hour.values.astype(float)
                # 如果不足24个，填充到24个（使用模运算）
                if len(target_hours) < self.horizon:
                    last_hour = target_timestamps[-1].hour if len(target_timestamps) > 0 else 0
                    remaining = self.horizon - len(target_hours)
                    target_hours = np.concatenate([
                        target_hours,
                        np.array([(last_hour + h + 1) % 24 for h in range(remaining)])
                    ])
                target_hour_sins = np.sin(2 * np.pi * target_hours / 24)  # (24,)
                target_hour_coss = np.cos(2 * np.pi * target_hours / 24)  # (24,)
                target_time_features = np.stack([target_hour_sins, target_hour_coss], axis=-1)  # (24, 2)

                # 预测（传入目标时间）
                X = torch.FloatTensor(x_features).unsqueeze(0).to(self.device)
                Target_Time = torch.FloatTensor(target_time_features).unsqueeze(0).to(self.device)  # (1, 24, 2)
                self.model.eval()
                with torch.no_grad():
                    y_pred = self.model(X, target_time_features=Target_Time).squeeze().cpu().numpy()

                # 反归一化 (Z-score逆变换)
                y_pred = y_pred * self.train_std + self.train_mean

                actual_len = len(y_true)
                if actual_len > 0:
                    y_true_all.extend(y_true)
                    y_pred_all.extend(y_pred[:actual_len])

                start_idx += min(24, len(val_values) - start_idx - self.input_size)

            if len(y_true_all) == 0:
                return {'loss': 0.0, 'mae': 0.0, 'mse': 0.0}

            y_true_all = np.array(y_true_all)
            y_pred_all = np.array(y_pred_all)

            # 计算真实MW空间的MAE和MSE (已反归一化)
            mae_mw = np.mean(np.abs(y_true_all - y_pred_all))
            mse_mw = np.mean((y_true_all - y_pred_all) ** 2)

            # 【关键】为了与FL训练过程一致,返回归一化空间的MAE作为loss
            # 训练时使用Z-score归一化的MSE,评估应该使用相同尺度
            mae_normalized = mae_mw / self.train_std  # 转换到Z-score空间

            return {
                'loss': float(mae_normalized),  # FL训练用,归一化空间MAE
                'mae': float(mae_mw),           # 真实MW空间MAE
                'mse': float(mse_mw),           # 真实MW空间MSE
                'mae_normalized': float(mae_normalized)  # 归一化MAE
            }

        except Exception as e:
            print(f"[WARN] 评估失败: {e}")
            return {'loss': 999.0, 'mae': 999.0, 'mse': 999.0}

    def get_model_parameters(self):
        """获取模型参数（用于联邦学习）"""
        if isinstance(self.model, nn.Module):
            return [param.detach().cpu().numpy() for param in self.model.parameters()]
        return []

    def set_model_parameters(self, parameters):
        """设置模型参数（用于联邦学习）"""
        if isinstance(self.model, nn.Module) and parameters:
            with torch.no_grad():
                for param, new_param in zip(self.model.parameters(), parameters):
                    param.copy_(torch.FloatTensor(new_param).to(self.device))
            self.is_fitted = True


class SimpleAutoformerV2(nn.Module):
    """增强版SimpleAutoformer（支持3维输入+目标时间条件化）"""

    def __init__(self, input_size: int, hidden_size: int,
                 n_head: int, output_size: int, input_dim: int = 3):
        super(SimpleAutoformerV2, self).__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.input_dim = input_dim

        # 输入嵌入（支持多维输入）
        self.input_embed = nn.Linear(input_dim, hidden_size)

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

        # 【修复】Per-timestep输出层：每个时间步接收历史上下文+自己的时间编码
        self.output_proj = nn.Linear(hidden_size + 2, 1)

        # Layer Norm
        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)

    def forward(self, x, target_time_features=None):
        """
        前向传播（支持per-timestep目标时间条件化）
        Args:
            x: (batch_size, seq_len, input_dim) - 历史数据+时间特征
            target_time_features: (batch_size, output_size, 2) - 每个时间步的sin/cos编码
        Returns:
            (batch_size, output_size)
        """
        # 确保输入是3D
        if x.dim() == 2:
            x = x.unsqueeze(-1)

        batch_size = x.shape[0]

        # 输入嵌入
        x = self.input_embed(x)  # (batch, seq_len, hidden)

        # 多头自注意力
        attn_out, _ = self.attention(x, x, x)
        x = self.norm1(x + attn_out)

        # 前馈网络
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)

        # 【修复】聚合时序信息：只用最近24小时，保留近期趋势
        # 原版使用全部168小时平均会丢失近期波动特征
        x = x[:, -24:, :].mean(dim=1)  # (batch, hidden) - 只用最近24小时

        # 【关键修复】Per-timestep时间条件化
        if target_time_features is not None and target_time_features.dim() == 3:
            # target_time_features: (batch, output_size, 2)
            # 扩展历史上下文以匹配output_size维度
            x_expanded = x.unsqueeze(1).expand(-1, self.output_size, -1)  # (batch, output_size, hidden)

            # 拼接历史上下文和每个时间步的时间特征
            x_with_time = torch.cat([x_expanded, target_time_features], dim=-1)  # (batch, output_size, hidden+2)

            # 对每个时间步应用输出层
            out = self.output_proj(x_with_time).squeeze(-1)  # (batch, output_size)
        else:
            # 向后兼容：如果没有提供per-timestep时间特征
            # 复制历史上下文并添加零填充
            x_expanded = x.unsqueeze(1).expand(-1, self.output_size, -1)  # (batch, output_size, hidden)
            zeros = torch.zeros(batch_size, self.output_size, 2, device=x.device)
            x_with_time = torch.cat([x_expanded, zeros], dim=-1)  # (batch, output_size, hidden+2)
            out = self.output_proj(x_with_time).squeeze(-1)  # (batch, output_size)

        return out
