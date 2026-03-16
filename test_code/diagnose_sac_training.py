"""
SAC训练诊断脚本
快速定位SAC训练不收敛的根本原因
"""

import sys
import os
import numpy as np
import json
import pandas as pd

# 添加父目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from game_layer.follower_optimizer import FollowerBOptimizer, FollowerCOptimizer
from game_layer.leader_sac import PowerGridEnv, LeaderSACAgent
import warnings
warnings.filterwarnings('ignore')


class SACDiagnostics:
    """SAC训练诊断工具"""

    def __init__(self):
        self.results = {}

        # 加载预测数据（用于测试）
        self.load_prediction_data()

    def load_prediction_data(self):
        """加载预测数据"""
        print("\n[1/5] 加载预测数据...")
        try:
            pred_file = 'visualization_results/prediction/prediction_results.json'
            with open(pred_file, 'r', encoding='utf-8') as f:
                pred_data = json.load(f)

            # 提取24小时预测数据（使用前24个点）
            horizon = min(24, len(pred_data['pred_median']))

            self.load_pred = {
                'lower': np.array(pred_data['pred_lower'][:horizon]),
                'median': np.array(pred_data['pred_median'][:horizon]),
                'upper': np.array(pred_data['pred_upper'][:horizon])
            }

            # 假设PV和风电预测（简化）
            self.pv_pred = {
                'lower': np.ones(horizon) * 0.2,
                'median': np.ones(horizon) * 0.3,
                'upper': np.ones(horizon) * 0.4
            }

            self.wind_pred = {
                'lower': np.ones(horizon) * 0.3,
                'median': np.ones(horizon) * 0.4,
                'upper': np.ones(horizon) * 0.5
            }

            print(f"  ✓ 成功加载 {horizon}小时预测数据")
            print(f"    负荷范围: [{self.load_pred['median'].min():.3f}, {self.load_pred['median'].max():.3f}] MW")

        except Exception as e:
            print(f"  ⚠ 无法加载预测数据，使用默认值: {e}")
            horizon = 24
            self.load_pred = {
                'lower': np.ones(horizon) * 2.0,
                'median': np.ones(horizon) * 2.5,
                'upper': np.ones(horizon) * 3.0
            }
            self.pv_pred = {
                'lower': np.ones(horizon) * 0.2,
                'median': np.ones(horizon) * 0.3,
                'upper': np.ones(horizon) * 0.4
            }
            self.wind_pred = {
                'lower': np.ones(horizon) * 0.3,
                'median': np.ones(horizon) * 0.4,
                'upper': np.ones(horizon) * 0.5
            }

    def test_follower_response(self):
        """测试A: Follower对不同电价的响应"""
        print("\n" + "="*70)
        print("[2/5] 测试Follower对电价的响应")
        print("="*70)

        # 初始化Follower优化器
        try:
            follower_b = FollowerBOptimizer()
            follower_c = FollowerCOptimizer()
            print("  ✓ Follower优化器初始化成功")
        except Exception as e:
            print(f"  ✗ Follower初始化失败: {e}")
            return False

        # 测试不同电价
        test_prices = [0.15, 0.3, 0.5, 0.7, 0.8]  # 元/kWh

        # 固定状态
        load = 0.5  # MW
        pv_pred = (0.2, 0.3, 0.4)
        wind_pred = (0.3, 0.4, 0.5)
        soc = 0.5

        print(f"\n  固定状态: 负荷={load}MW, PV={pv_pred[1]}MW, 风电={wind_pred[1]}MW, SOC={soc}")
        print("\n  测试结果:")
        print("  " + "-"*66)
        print(f"  {'电价(元/kWh)':>12} | {'P_buy(MW)':>10} | {'P_sell(MW)':>10} | {'成本(元)':>10} | {'可行'})")
        print("  " + "-"*66)

        responses_b = []
        responses_c = []

        for price in test_prices:
            # Follower B
            result_b = follower_b.optimize(
                price=price,
                load=load * 0.25,  # B网占25%
                pv_pred=pv_pred,
                wind_pred=wind_pred,
                soc_init=soc
            )

            # Follower C
            result_c = follower_c.optimize(
                price=price,
                load=load * 0.15,  # C网占15%
                pv_pred=pv_pred,
                soc_init=soc
            )

            responses_b.append(result_b)
            responses_c.append(result_c)

            print(f"  {price:>12.2f} | {result_b['P_buy']:>10.4f} | {result_b['P_sell']:>10.4f} | {result_b['cost']:>10.4f} | {'✓' if result_b['feasible'] else '✗'}")

        # 检查响应是否随电价变化
        p_buy_values = [r['P_buy'] for r in responses_b]
        p_buy_std = np.std(p_buy_values)

        print("\n  分析:")
        if p_buy_std < 0.01:
            print(f"  ✗ Follower购电几乎不变 (std={p_buy_std:.4f})，可能返回固定值！")
            self.results['follower_working'] = False
        else:
            print(f"  ✓ Follower正常响应电价变化 (购电std={p_buy_std:.4f})")
            # 检查趋势
            if p_buy_values[0] > p_buy_values[-1]:
                print(f"  ✓ 符合预期：电价↑ → 购电↓ ({p_buy_values[0]:.3f} → {p_buy_values[-1]:.3f}MW)")
            else:
                print(f"  ⚠ 异常：电价↑但购电↑ ({p_buy_values[0]:.3f} → {p_buy_values[-1]:.3f}MW)")
            self.results['follower_working'] = True

        self.results['follower_responses'] = {
            'prices': test_prices,
            'P_buy_b': p_buy_values,
            'feasible_all': all(r['feasible'] for r in responses_b)
        }

        return True

    def decompose_reward(self):
        """测试B: 分解奖励组成"""
        print("\n" + "="*70)
        print("[3/5] 分解奖励组成")
        print("="*70)

        # 创建环境和Follower
        try:
            follower_b = FollowerBOptimizer()
            follower_c = FollowerCOptimizer()
            env = PowerGridEnv(
                config_path="utils/config.yaml",
                follower_b_optimizer=follower_b,
                follower_c_optimizer=follower_c
            )
            print("  ✓ 环境创建成功")
        except Exception as e:
            print(f"  ✗ 环境创建失败: {e}")
            return False

        # 设置预测序列
        env.set_prediction_sequence(
            load_pred=self.load_pred,
            pv_pred=self.pv_pred,
            wind_pred=self.wind_pred,
            soc=0.5
        )

        # 运行几个episode，记录奖励组成
        num_episodes = 5
        print(f"\n  运行 {num_episodes} 个episodes，分析奖励组成...")

        all_rewards = []
        all_economic = []
        all_voltage_penalty = []
        all_loss_penalty = []

        for ep in range(num_episodes):
            state, _ = env.reset()
            episode_rewards = []
            episode_economic = []
            episode_voltage = []
            episode_loss = []

            # 随机策略
            for step in range(24):
                action = env.action_space.sample()

                # 手动计算各项奖励（模拟_compute_reward）
                price = action[0] * (env.price_max - env.price_min) + env.price_min
                load = state[1]
                pv_pred = (state[3], state[4], state[5])
                wind_pred = (state[6], state[7], state[8])
                soc = state[9]

                # Follower响应
                result_b = follower_b.optimize(price=price, load=load*0.25, pv_pred=pv_pred, wind_pred=wind_pred, soc_init=soc)
                result_c = follower_c.optimize(price=price, load=load*0.15, pv_pred=pv_pred, soc_init=soc)

                # 计算各项（参考leader_sac.py:109-192）
                P_sell_total = result_b.get('P_buy', 0) + result_c.get('P_buy', 0)
                P_buy_total = result_b.get('P_sell', 0) + result_c.get('P_sell', 0)

                sale_revenue = price * P_sell_total
                purchase_cost = price * 0.8 * P_buy_total
                economic = (sale_revenue - purchase_cost) * env.w_economic

                voltage_penalty = 0
                if not result_b.get('feasible', True):
                    voltage_penalty += env.voltage_penalty_coef
                if not result_c.get('feasible', True):
                    voltage_penalty += env.voltage_penalty_coef
                voltage_penalty *= env.w_voltage

                total_transfer = P_sell_total + P_buy_total
                loss_penalty = 0.02 * total_transfer * env.w_loss

                episode_economic.append(economic)
                episode_voltage.append(voltage_penalty)
                episode_loss.append(loss_penalty)

                # 执行
                state, reward, terminated, truncated, info = env.step(action)
                episode_rewards.append(reward)

                if terminated or truncated:
                    break

            all_rewards.extend(episode_rewards)
            all_economic.extend(episode_economic)
            all_voltage_penalty.extend(episode_voltage)
            all_loss_penalty.extend(episode_loss)

        # 统计
        avg_reward = np.mean(all_rewards)
        avg_economic = np.mean(all_economic)
        avg_voltage = np.mean(all_voltage_penalty)
        avg_loss = np.mean(all_loss_penalty)

        print("\n  奖励组成分析 (平均值):")
        print("  " + "-"*66)
        print(f"  总奖励:       {avg_reward:>10.4f}")
        print(f"  经济效益:     {avg_economic:>10.4f}  ({avg_economic/abs(avg_reward)*100 if avg_reward!=0 else 0:>6.1f}%)")
        print(f"  电压惩罚:     {-avg_voltage:>10.4f}  ({-avg_voltage/abs(avg_reward)*100 if avg_reward!=0 else 0:>6.1f}%)")
        print(f"  网损惩罚:     {-avg_loss:>10.4f}  ({-avg_loss/abs(avg_reward)*100 if avg_reward!=0 else 0:>6.1f}%)")
        print("  " + "-"*66)

        # 诊断
        print("\n  诊断:")
        if avg_reward < 0:
            print(f"  ⚠ 平均奖励为负 ({avg_reward:.4f})，系统总体亏损")

        if abs(avg_voltage) > abs(avg_economic):
            print(f"  ✗ 电压惩罚过大 ({avg_voltage:.4f} vs 经济{avg_economic:.4f})")
            print(f"     → 建议降低 voltage_penalty_coef (当前10.0 → 3.0)")
        else:
            print(f"  ✓ 电压惩罚合理 ({avg_voltage:.4f} < 经济{avg_economic:.4f})")

        if avg_economic < 0:
            print(f"  ⚠ 经济效益为负，可能是购电成本>售电收入")

        self.results['reward_decomposition'] = {
            'avg_reward': avg_reward,
            'avg_economic': avg_economic,
            'avg_voltage_penalty': avg_voltage,
            'avg_loss_penalty': avg_loss,
            'voltage_dominates': abs(avg_voltage) > abs(avg_economic)
        }

        return True

    def compare_strategies(self):
        """测试C: 对比不同策略"""
        print("\n" + "="*70)
        print("[4/5] 对比策略性能")
        print("="*70)

        # 创建环境
        try:
            follower_b = FollowerBOptimizer()
            follower_c = FollowerCOptimizer()
            env = PowerGridEnv(
                config_path="utils/config.yaml",
                follower_b_optimizer=follower_b,
                follower_c_optimizer=follower_c
            )
            env.set_prediction_sequence(
                load_pred=self.load_pred,
                pv_pred=self.pv_pred,
                wind_pred=self.wind_pred,
                soc=0.5
            )
        except Exception as e:
            print(f"  ✗ 环境创建失败: {e}")
            return False

        # 策略1: 随机策略
        print("\n  [策略1] 随机策略...")
        random_rewards = []
        for ep in range(10):
            state, _ = env.reset()
            ep_reward = 0
            for step in range(24):
                action = env.action_space.sample()
                state, reward, terminated, truncated, info = env.step(action)
                ep_reward += reward
                if terminated or truncated:
                    break
            random_rewards.append(ep_reward)

        random_mean = np.mean(random_rewards)
        random_std = np.std(random_rewards)
        print(f"    平均奖励: {random_mean:.3f} ± {random_std:.3f}")

        # 策略2: 固定电价策略
        print("\n  [策略2] 固定电价 (0.5元/kWh)...")
        fixed_rewards = []
        for ep in range(10):
            state, _ = env.reset()
            ep_reward = 0
            for step in range(24):
                action = np.array([0.5], dtype=np.float32)  # 固定中间电价
                state, reward, terminated, truncated, info = env.step(action)
                ep_reward += reward
                if terminated or truncated:
                    break
            fixed_rewards.append(ep_reward)

        fixed_mean = np.mean(fixed_rewards)
        fixed_std = np.std(fixed_rewards)
        print(f"    平均奖励: {fixed_mean:.3f} ± {fixed_std:.3f}")

        # 策略3: 尝试加载训练好的SAC模型
        print("\n  [策略3] SAC当前策略...")
        try:
            # 尝试加载模型
            from stable_baselines3 import SAC
            model_path = "checkpoints/leader_sac_model.zip"

            if os.path.exists(model_path):
                model = SAC.load(model_path, env=env)
                print(f"    ✓ 成功加载模型: {model_path}")

                sac_rewards = []
                for ep in range(10):
                    state, _ = env.reset()
                    ep_reward = 0
                    for step in range(24):
                        action, _ = model.predict(state, deterministic=True)
                        state, reward, terminated, truncated, info = env.step(action)
                        ep_reward += reward
                        if terminated or truncated:
                            break
                    sac_rewards.append(ep_reward)

                sac_mean = np.mean(sac_rewards)
                sac_std = np.std(sac_rewards)
                print(f"    平均奖励: {sac_mean:.3f} ± {sac_std:.3f}")

                self.results['sac_loaded'] = True
                self.results['sac_mean'] = sac_mean
                self.results['sac_std'] = sac_std
            else:
                print(f"    ⚠ 模型文件不存在: {model_path}")
                self.results['sac_loaded'] = False
                sac_mean = None
                sac_std = None

        except Exception as e:
            print(f"    ✗ 加载SAC模型失败: {e}")
            self.results['sac_loaded'] = False
            sac_mean = None
            sac_std = None

        # 对比结果
        print("\n  策略性能对比:")
        print("  " + "-"*66)
        print(f"  {'策略':20} | {'平均奖励':>12} | {'标准差':>10} | {'相对改善':>10}")
        print("  " + "-"*66)
        print(f"  {'随机策略':20} | {random_mean:>12.3f} | {random_std:>10.3f} | {0:>10.1f}%")
        print(f"  {'固定策略(0.5元)':20} | {fixed_mean:>12.3f} | {fixed_std:>10.3f} | {(fixed_mean-random_mean)/abs(random_mean)*100:>10.1f}%")
        if sac_mean is not None:
            print(f"  {'SAC当前策略':20} | {sac_mean:>12.3f} | {sac_std:>10.3f} | {(sac_mean-random_mean)/abs(random_mean)*100:>10.1f}%")
        print("  " + "-"*66)

        # 诊断
        print("\n  诊断:")
        if sac_mean is not None:
            if sac_mean > fixed_mean + 0.2:
                print(f"  ✓ SAC策略优于固定策略 (改善 {sac_mean-fixed_mean:.3f})")
            elif sac_mean > fixed_mean:
                print(f"  ⚠ SAC略优于固定策略 (仅改善 {sac_mean-fixed_mean:.3f})，学习效果不明显")
            else:
                print(f"  ✗ SAC不如固定策略，说明没有学到有效策略！")

        self.results['strategy_comparison'] = {
            'random_mean': random_mean,
            'fixed_mean': fixed_mean,
            'sac_mean': sac_mean
        }

        return True

    def generate_report(self):
        """生成诊断报告"""
        print("\n" + "="*70)
        print("[5/5] 诊断报告总结")
        print("="*70)

        print("\n📊 核心问题定位:")
        print("-" * 70)

        # 问题1: Follower是否工作
        if not self.results.get('follower_working', True):
            print("\n❌ **问题1: Follower未正常响应电价变化**")
            print("   → 可能是Follower优化器未正确初始化")
            print("   → Leader无法学到有效的电价策略")
            print("   → 修复措施: 检查train_complete_system.py中Follower的初始化")
        else:
            print("\n✅ 问题1: Follower正常工作")

        # 问题2: 奖励函数
        if self.results.get('reward_decomposition', {}).get('voltage_dominates', False):
            print("\n❌ **问题2: 电压惩罚过大，主导奖励信号**")
            print("   → voltage_penalty_coef = 10.0 太高")
            print("   → 智能体只学到避免不可行，学不到优化经济")
            print("   → 修复措施: 降低 voltage_penalty_coef 到 3.0-5.0")
        else:
            print("\n✅ 问题2: 奖励函数权重基本合理")

        # 问题3: 策略性能
        if self.results.get('sac_loaded', False):
            sac_mean = self.results.get('sac_mean', 0)
            fixed_mean = self.results.get('strategy_comparison', {}).get('fixed_mean', 0)
            if sac_mean <= fixed_mean:
                print("\n❌ **问题3: SAC策略不如简单固定策略**")
                print(f"   → SAC: {sac_mean:.3f} vs 固定: {fixed_mean:.3f}")
                print("   → 说明训练没有学到有效策略")
                print("   → 可能原因: 训练步数不足(10k太少)、环境太简单")
                print("   → 修复措施: 增加训练到30-50k步，增加环境多样性")
            else:
                print(f"\n⚠️  问题3: SAC略优于固定策略，但改善不明显")
                print(f"   → 改善幅度: {sac_mean-fixed_mean:.3f}")

        # 总结建议
        print("\n" + "="*70)
        print("🔧 修复建议（按优先级）:")
        print("="*70)

        priority = 1

        if not self.results.get('follower_working', True):
            print(f"\n{priority}. **检查Follower初始化**")
            print("   - 打开 train_complete_system.py")
            print("   - 确认 FollowerBOptimizer() 和 FollowerCOptimizer() 正确传递给 LeaderSACAgent")
            priority += 1

        if self.results.get('reward_decomposition', {}).get('voltage_dominates', False):
            print(f"\n{priority}. **调整奖励函数参数**")
            print("   - 修改 utils/config.yaml:")
            print("     voltage_penalty_coef: 10.0 → 3.0")
            print("   - 或直接修改 game_layer/leader_sac.py:78")
            priority += 1

        print(f"\n{priority}. **增加训练步数**")
        print("   - 当前仅训练了10,000步（10%）")
        print("   - 建议至少30,000步（约15-20分钟）")
        print("   - 完整训练: 100,000步（1-2小时）")
        priority += 1

        print(f"\n{priority}. **监控训练过程**")
        print("   - 记录 actor_loss, critic_loss")
        print("   - 分解奖励组成（economic, voltage, loss）")
        print("   - 确认奖励曲线上升")

        print("\n" + "="*70)
        print("诊断完成！请根据以上建议进行修复。")
        print("="*70)

        # 保存诊断结果
        report_path = "test_code/diagnostic_report.json"
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2)
        print(f"\n详细诊断结果已保存到: {report_path}")

        return self.results


def main():
    """主函数"""
    print("\n" + "="*70)
    print(" SAC训练诊断工具")
    print("="*70)
    print("\n目标: 快速定位SAC训练不收敛的根本原因\n")

    # 创建诊断工具
    diag = SACDiagnostics()

    # 执行诊断
    try:
        # 测试A: Follower响应
        diag.test_follower_response()

        # 测试B: 奖励分解
        diag.decompose_reward()

        # 测试C: 策略对比
        diag.compare_strategies()

        # 生成报告
        results = diag.generate_report()

        return results

    except Exception as e:
        print(f"\n✗ 诊断过程出错: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    results = main()
