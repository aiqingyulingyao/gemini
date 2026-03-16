"""
Leader SAC强化学习代理
网络A作为Leader，使用Soft Actor-Critic (SAC)算法学习最优电价策略
基于预测区间的鲁棒奖励设计
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, Tuple, Optional
import yaml
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
import gymnasium as gym
from gymnasium import spaces


class PowerGridEnv(gym.Env):
    """
    电网环境
    状态: [负荷预测下界, 负荷预测中值, 负荷预测上界, PV预测下界, PV预测中值, PV预测上界,
          风电预测下界, 风电预测中值, 风电预测上界, 储能SOC]
    动作: 电价 ∈ [price_min, price_max]
    """

    def __init__(self,
                 config_path: str = "utils/config.yaml",
                 follower_b_optimizer=None,
                 follower_c_optimizer=None):
        """
        初始化环境

        Args:
            config_path: 配置文件路径
            follower_b_optimizer: Follower B优化器
            follower_c_optimizer: Follower C优化器
        """
        super(PowerGridEnv, self).__init__()

        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)

        self.game_config = self.config.get('game', {})
        self.leader_config = self.game_config.get('leader', {})
        self.reward_config = self.config.get('reinforcement_learning', {}).get('reward', {})

        # 电价范围
        self.price_min = self.leader_config.get('price_min', 0.05)
        self.price_max = self.leader_config.get('price_max', 0.50)

        # 状态空间: 10维
        # [load_lower, load_median, load_upper,
        #  pv_lower, pv_median, pv_upper,
        #  wind_lower, wind_median, wind_upper,
        #  soc]
        self.observation_space = spaces.Box(
            low=np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0]),
            high=np.array([10, 10, 10, 5, 5, 5, 5, 5, 5, 1.0]),
            dtype=np.float32
        )

        # 动作空间: 电价 (归一化到[0, 1])
        self.action_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(1,),
            dtype=np.float32
        )

        # Follower优化器
        self.follower_b = follower_b_optimizer
        self.follower_c = follower_c_optimizer

        # 奖励权重
        self.w_economic = self.reward_config.get('economic', 1.0)
        self.w_voltage = self.reward_config.get('voltage', 0.5)
        self.w_loss = self.reward_config.get('loss', 0.3)
        self.voltage_penalty_coef = self.reward_config.get('voltage_penalty_coef', 10.0)

        # 当前状态
        self.state = None
        self.current_step = 0
        self.max_steps = 24

        # === 新增: 预测序列支持(用于训练) ===
        self.prediction_sequence = None  # 24小时预测数据序列
        self.prediction_index = 0        # 当前使用的预测数据索引

    def set_prediction_sequence(self,
                                load_pred: Dict[str, np.ndarray],
                                pv_pred: Dict[str, np.ndarray],
                                wind_pred: Dict[str, np.ndarray],
                                soc: float = 0.5):
        """
        设置24小时预测数据序列（用于训练）

        训练时，环境会自动循环使用这24小时的预测数据，每次reset()使用下一个时刻的数据

        Args:
            load_pred: 负荷预测区间 {'lower': [24], 'median': [24], 'upper': [24]}
            pv_pred: PV预测区间 {'lower': [24], 'median': [24], 'upper': [24]}
            wind_pred: 风电预测区间 {'lower': [24], 'median': [24], 'upper': [24]}
            soc: 储能SOC (默认0.5)

        Example:
            >>> env.set_prediction_sequence(
            ...     load_pred={'lower': [...], 'median': [...], 'upper': [...]},
            ...     pv_pred={'lower': [...], 'median': [...], 'upper': [...]},
            ...     wind_pred={'lower': [...], 'median': [...], 'upper': [...]},
            ...     soc=0.5
            ... )
            >>> model.learn(total_timesteps=1000)  # 训练时会自动循环使用预测数据
        """
        # 验证数据长度
        horizon = len(load_pred['median'])
        if len(pv_pred['median']) != horizon or len(wind_pred['median']) != horizon:
            raise ValueError(f"预测数据长度不一致: load={len(load_pred['median'])}, "
                           f"pv={len(pv_pred['median'])}, wind={len(wind_pred['median'])}")

        # 存储预测序列
        self.prediction_sequence = {
            'load': load_pred,
            'pv': pv_pred,
            'wind': wind_pred,
            'soc': soc,
            'horizon': horizon
        }
        self.prediction_index = 0

        print(f"[PowerGridEnv] 预测序列已设置 (共{horizon}小时数据)")

    def reset(self, seed=None, options=None):
        """
        重置环境（必须使用真实预测数据）

        两种工作模式:
        1. 训练模式: 使用set_prediction_sequence()提前设置24小时数据，reset()时自动循环
        2. 推理模式: 通过options['real_predictions']提供单步数据

        Args:
            seed: 随机种子
            options: 可选，包含'real_predictions'键的字典
                    格式: {
                        'load': (lower, median, upper),
                        'pv': (lower, median, upper),
                        'wind': (lower, median, upper),
                        'soc': float
                    }

        Returns:
            (state, info)
        """
        super().reset(seed=seed)

        # === 模式1: 使用预测序列（训练模式）===
        if self.prediction_sequence is not None:
            # 获取当前索引的预测数据
            idx = self.prediction_index
            horizon = self.prediction_sequence['horizon']

            self.state = np.array([
                self.prediction_sequence['load']['lower'][idx],    # 负荷下界
                self.prediction_sequence['load']['median'][idx],   # 负荷中值
                self.prediction_sequence['load']['upper'][idx],    # 负荷上界
                self.prediction_sequence['pv']['lower'][idx],      # PV下界
                self.prediction_sequence['pv']['median'][idx],     # PV中值
                self.prediction_sequence['pv']['upper'][idx],      # PV上界
                self.prediction_sequence['wind']['lower'][idx],    # 风电下界
                self.prediction_sequence['wind']['median'][idx],   # 风电中值
                self.prediction_sequence['wind']['upper'][idx],    # 风电上界
                self.prediction_sequence['soc']                    # 储能SOC
            ], dtype=np.float32)

            # 循环到下一个时刻（实现24小时循环训练）
            self.prediction_index = (self.prediction_index + 1) % horizon

            self.current_step = 0
            return self.state, {}

        # === 模式2: 使用单步数据（推理模式，保持向后兼容）===
        if options is None or 'real_predictions' not in options:
            raise ValueError(
                "❌ SAC环境reset必须提供真实预测数据！\n"
                "两种方式:\n"
                "1. 训练模式: env.set_prediction_sequence(...) 然后 model.learn(...)\n"
                "2. 推理模式: env.reset(options={'real_predictions': {...}})\n"
            )

        real_pred = options['real_predictions']

        # 验证数据完整性
        required_keys = ['load', 'pv', 'wind', 'soc']
        for key in required_keys:
            if key not in real_pred:
                raise ValueError(f"真实预测数据缺少'{key}'字段")

        # 使用真实预测数据设置状态
        self.state = np.array([
            real_pred['load'][0],    # 负荷下界
            real_pred['load'][1],    # 负荷中值
            real_pred['load'][2],    # 负荷上界
            real_pred['pv'][0],      # PV下界
            real_pred['pv'][1],      # PV中值
            real_pred['pv'][2],      # PV上界
            real_pred['wind'][0],    # 风电下界
            real_pred['wind'][1],    # 风电中值
            real_pred['wind'][2],    # 风电上界
            real_pred['soc']         # 储能SOC
        ], dtype=np.float32)

        self.current_step = 0

        return self.state, {}

    def set_state(self, load_pred: Tuple, pv_pred: Tuple, wind_pred: Tuple, soc: float):
        """
        设置当前状态

        Args:
            load_pred: (lower, median, upper) 负荷预测 MW
            pv_pred: (lower, median, upper) PV预测 MW
            wind_pred: (lower, median, upper) 风电预测 MW
            soc: 储能SOC
        """
        self.state = np.array([
            load_pred[0], load_pred[1], load_pred[2],
            pv_pred[0], pv_pred[1], pv_pred[2],
            wind_pred[0], wind_pred[1], wind_pred[2],
            soc
        ], dtype=np.float32)

    def step(self, action):
        """
        执行一步

        Args:
            action: 归一化的电价 [0, 1]

        Returns:
            observation, reward, terminated, truncated, info
        """
        # 反归一化动作到实际电价
        price = action[0] * (self.price_max - self.price_min) + self.price_min

        # 获取预测值
        load = self.state[1]  # 使用中值
        pv_pred = (self.state[3], self.state[4], self.state[5])
        wind_pred = (self.state[6], self.state[7], self.state[8])
        soc = self.state[9]

        # Follower响应
        if self.follower_b is not None:
            result_b = self.follower_b.optimize(
                price=price,
                load=load * 0.25,  # B网占25%
                pv_pred=pv_pred,
                wind_pred=wind_pred,
                soc_init=soc
            )
        else:
            result_b = {'P_buy': 0.1, 'P_sell': 0.0, 'cost': 0.05, 'feasible': True}

        if self.follower_c is not None:
            result_c = self.follower_c.optimize(
                price=price,
                load=load * 0.15,  # C网占15%
                pv_pred=pv_pred,
                soc_init=soc
            )
        else:
            result_c = {'P_buy': 0.05, 'P_sell': 0.0, 'cost': 0.02, 'feasible': True}

        # 计算奖励
        reward = self._compute_reward(price, result_b, result_c, load)

        # 更新步数
        self.current_step += 1
        terminated = self.current_step >= self.max_steps
        truncated = False

        # 更新状态(简化: 保持不变)
        info = {
            'price': price,
            'P_buy_b': result_b.get('P_buy', 0),
            'P_sell_b': result_b.get('P_sell', 0),
            'P_buy_c': result_c.get('P_buy', 0),
            'P_sell_c': result_c.get('P_sell', 0),
            'reward': reward
        }

        return self.state, reward, terminated, truncated, info

    def _compute_reward(self, price, result_b, result_c, load):
        """
        计算奖励函数（增强：区间鲁棒性）

        奖励 = 经济效益 - 电压惩罚 - 网损惩罚 - 区间不确定性惩罚

        Args:
            price: 电价
            result_b: Follower B结果
            result_c: Follower C结果
            load: 负荷

        Returns:
            reward
        """
        # 1. 经济效益 (售电收入 - 购电成本)
        P_sell_total = result_b.get('P_buy', 0) + result_c.get('P_buy', 0)
        P_buy_total = result_b.get('P_sell', 0) + result_c.get('P_sell', 0)

        sale_revenue = price * P_sell_total  # A网售电收入
        purchase_cost = price * 0.8 * P_buy_total  # A网购电成本(从外网购电更便宜)

        economic_benefit = (sale_revenue - purchase_cost) * self.w_economic

        # 2. 电压惩罚 (简化: 如果Follower不可行，给大惩罚)
        voltage_penalty = 0
        if not result_b.get('feasible', True):
            voltage_penalty += self.voltage_penalty_coef
        if not result_c.get('feasible', True):
            voltage_penalty += self.voltage_penalty_coef

        voltage_penalty *= self.w_voltage

        # 3. 网损惩罚 (简化: 按传输功率估算)
        total_transfer = P_sell_total + P_buy_total
        loss_penalty = 0.02 * total_transfer * self.w_loss

        # === 新增：区间鲁棒性处理（可选启用）===
        robust_penalty = 0
        if hasattr(self, 'use_robust_reward') and self.use_robust_reward:
            # 4.1 提取预测区间
            load_lower = self.state[0]
            load_median = self.state[1]
            load_upper = self.state[2]

            pv_lower = self.state[3]
            pv_median = self.state[4]
            pv_upper = self.state[5]

            wind_lower = self.state[6]
            wind_median = self.state[7]
            wind_upper = self.state[8]

            # 4.2 计算区间不确定性度量
            load_uncertainty = (load_upper - load_lower) / (load_median + 1e-6)
            pv_uncertainty = (pv_upper - pv_lower) / (pv_median + 1e-6)
            wind_uncertainty = (wind_upper - wind_lower) / (wind_median + 1e-6)

            total_uncertainty = (load_uncertainty + pv_uncertainty + wind_uncertainty) / 3.0

            # 4.3 最坏情况模拟（负荷高、新能源低）
            if self.follower_b is not None:
                try:
                    result_b_worst = self.follower_b.optimize(
                        price=price,
                        load=load_upper * 0.25,  # B网占25%负荷，取上界
                        pv_pred=(pv_lower, pv_lower, pv_lower),  # PV取下界
                        wind_pred=(wind_lower, wind_lower, wind_lower),  # 风电取下界
                        soc_init=self.state[9]
                    )

                    # 如果最坏情况不可行，给大惩罚
                    if not result_b_worst.get('feasible', False):
                        robust_penalty += 3.0 * self.voltage_penalty_coef

                except Exception:
                    # 优化失败视为不可行
                    robust_penalty += 2.0 * self.voltage_penalty_coef

            # 4.4 不确定性比例惩罚（高不确定性→高惩罚）
            uncertainty_penalty = 0.15 * total_uncertainty * abs(economic_benefit)
            robust_penalty += uncertainty_penalty

            # 4.5 保守性调整（降低对高不确定性情况的奖励）
            if total_uncertainty > 0.3:  # 不确定性超过30%
                economic_benefit *= (1.0 - 0.5 * total_uncertainty)  # 最多降低50%

        # === 5. 峰谷差激励（鼓励电价跟随负荷变化）===
        # 负荷归一化到[0, 1]
        load_ratio = min(load / 5.0, 1.0)  # 假设最大负荷5MW
        # 电价归一化到[0, 1]
        price_normalized = (price - self.price_min) / (self.price_max - self.price_min)
        # 奖励电价与负荷同向变化（高负荷→高电价，低负荷→低电价）
        price_load_alignment = abs(price_normalized - 0.5) * load_ratio * 0.3
        peak_valley_incentive = price_load_alignment * self.w_economic

        # 总奖励
        reward = economic_benefit - voltage_penalty - loss_penalty - robust_penalty + peak_valley_incentive

        return reward


class LeaderSACAgent:
    """Leader SAC代理"""

    def __init__(self,
                 config_path: str = "utils/config.yaml",
                 follower_b_optimizer=None,
                 follower_c_optimizer=None,
                 use_robust_reward: bool = False):
        """
        初始化SAC代理

        Args:
            config_path: 配置文件路径
            follower_b_optimizer: Follower B优化器
            follower_c_optimizer: Follower C优化器
            use_robust_reward: 是否启用区间鲁棒奖励（默认False保持兼容）
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)

        self.sac_config = self.config.get('game', {}).get('leader', {}).get('sac_params', {})

        # 创建环境
        self.env = PowerGridEnv(
            config_path=config_path,
            follower_b_optimizer=follower_b_optimizer,
            follower_c_optimizer=follower_c_optimizer
        )

        # === 启用鲁棒奖励（可选）===
        if use_robust_reward:
            self.env.use_robust_reward = True
            print("[Leader SAC] 启用区间鲁棒奖励机制")
        else:
            self.env.use_robust_reward = False
            print("[Leader SAC] 使用标准奖励函数")

        # 创建SAC模型
        self.model = SAC(
            "MlpPolicy",
            self.env,
            learning_rate=self.sac_config.get('learning_rate', 0.0003),
            buffer_size=self.sac_config.get('buffer_size', 100000),
            batch_size=self.sac_config.get('batch_size', 256),
            gamma=self.sac_config.get('gamma', 0.99),
            tau=self.sac_config.get('tau', 0.005),
            ent_coef=self.sac_config.get('ent_coef', 'auto'),
            train_freq=self.sac_config.get('train_freq', 1),
            gradient_steps=self.sac_config.get('gradient_steps', 1),
            verbose=1
        )

        self.is_trained = False

    def train(self, total_timesteps: int = 10000):
        """
        训练SAC代理

        Args:
            total_timesteps: 训练步数

        Returns:
            training_history: Dict with real training data (rewards, losses)
        """
        print(f"开始训练SAC代理 ({total_timesteps} 步)")

        # Create callback to record training history
        history_callback = TrainingHistoryCallback()

        # Train with callback
        self.model.learn(total_timesteps=total_timesteps, callback=history_callback)
        self.is_trained = True

        print("训练完成")
        print(f"  记录了 {len(history_callback.episode_rewards)} 个episodes的真实数据")

        # Return real training history
        return history_callback.get_history()

    def predict_price(self,
                      load_pred: Tuple,
                      pv_pred: Tuple,
                      wind_pred: Tuple,
                      soc: float) -> float:
        """
        预测最优电价

        Args:
            load_pred: 负荷预测区间
            pv_pred: PV预测区间
            wind_pred: 风电预测区间
            soc: 储能SOC

        Returns:
            最优电价 (元/kWh)
        """
        # 设置环境状态
        self.env.set_state(load_pred, pv_pred, wind_pred, soc)

        # 预测动作
        action, _ = self.model.predict(self.env.state, deterministic=True)

        # 反归一化到实际电价
        price = action[0] * (self.env.price_max - self.env.price_min) + self.env.price_min

        return float(price)

    def save(self, path: str):
        """保存模型"""
        self.model.save(path)
        print(f"模型已保存到 {path}")

    def load(self, path: str):
        """加载模型"""
        self.model = SAC.load(path, env=self.env)
        self.is_trained = True
        print(f"模型已从 {path} 加载")


if __name__ == "__main__":
    # 测试Leader SAC代理
    print("=" * 60)
    print("测试Leader SAC代理")
    print("=" * 60)

    # 创建Follower优化器
    from follower_optimizer import FollowerBOptimizer, FollowerCOptimizer

    follower_b = FollowerBOptimizer()
    follower_c = FollowerCOptimizer()

    # 创建Leader代理
    agent = LeaderSACAgent(
        follower_b_optimizer=follower_b,
        follower_c_optimizer=follower_c
    )

    # 训练(快速测试，只训练少量步数)
    print("\n开始快速训练...")
    agent.train(total_timesteps=1000)

    # 测试预测
    print("\n测试电价预测:")
    for i in range(3):
        load_pred = (2.0 + i*0.5, 2.5 + i*0.5, 3.0 + i*0.5)
        pv_pred = (0.3, 0.5, 0.7)
        wind_pred = (0.4, 0.6, 0.8)
        soc = 0.5

        price = agent.predict_price(load_pred, pv_pred, wind_pred, soc)
        print(f"  场景{i+1}: 负荷={load_pred[1]:.2f}MW, 预测电价={price:.4f}元/kWh")

    print("\n" + "=" * 60)
    print("SAC代理测试完成")
    print("=" * 60)


class TrainingHistoryCallback(BaseCallback):
    """
    Record real training history for visualization
    """
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []
        self.actor_losses = []
        self.critic_losses = []
        self.current_episode_reward = 0
        self.current_episode_length = 0

    def _on_step(self) -> bool:
        # Accumulate reward
        self.current_episode_reward += self.locals['rewards'][0]
        self.current_episode_length += 1

        # Check if episode is done
        if self.locals['dones'][0]:
            self.episode_rewards.append(self.current_episode_reward)
            self.episode_lengths.append(self.current_episode_length)
            self.current_episode_reward = 0
            self.current_episode_length = 0

        # Record losses from logger if available
        if hasattr(self.model, 'logger') and self.model.logger is not None:
            try:
                # Get losses from logger's name_to_value dict
                if hasattr(self.model.logger, 'name_to_value'):
                    actor_loss = self.model.logger.name_to_value.get('train/actor_loss', None)
                    critic_loss = self.model.logger.name_to_value.get('train/critic_loss', None)

                    if actor_loss is not None:
                        self.actor_losses.append(actor_loss)
                    if critic_loss is not None:
                        self.critic_losses.append(critic_loss)
            except:
                pass

        return True

    def get_history(self):
        """Return training history as dict"""
        return {
            'episode_rewards': self.episode_rewards,
            'episode_lengths': self.episode_lengths,
            'actor_losses': self.actor_losses,
            'critic_losses': self.critic_losses
        }
