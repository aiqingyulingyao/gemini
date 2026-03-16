"""
可视化工具函数
用于Jupyter Notebook中的高质量图表生成
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

# 设置全局样式
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS']  # 支持中文
plt.rcParams['axes.unicode_minus'] = False  # 正确显示负号
plt.rcParams['figure.dpi'] = 120
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['figure.figsize'] = (10, 6)

# Seaborn样式
sns.set_style("whitegrid")
sns.set_palette("husl")


def plot_training_curves(history: Dict[str, List[float]],
                         title: str = "Training Progress",
                         figsize: Tuple[int, int] = (15, 5)):
    """
    绘制SAC训练曲线

    Args:
        history: 包含'episode_reward', 'actor_loss', 'critic_loss'等的字典
        title: 图表标题
        figsize: 图表大小
    """
    fig, axes = plt.subplots(1, 3, figsize=figsize)

    # Episode奖励
    if 'episode_reward' in history:
        rewards = history['episode_reward']
        axes[0].plot(rewards, alpha=0.3, label='Raw', color='#3498db')
        # 移动平均
        window = min(50, len(rewards) // 10)
        if len(rewards) > window:
            ma = pd.Series(rewards).rolling(window=window).mean()
            axes[0].plot(ma, label=f'MA({window})', linewidth=2, color='#e74c3c')
        axes[0].set_xlabel('Episode', fontsize=12)
        axes[0].set_ylabel('Reward', fontsize=12)
        axes[0].set_title('Episode Reward', fontsize=14, fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

    # Actor Loss
    if 'actor_loss' in history:
        axes[1].plot(history['actor_loss'], color='#2ecc71', linewidth=1.5)
        axes[1].set_xlabel('Training Step', fontsize=12)
        axes[1].set_ylabel('Loss', fontsize=12)
        axes[1].set_title('Actor Loss', fontsize=14, fontweight='bold')
        axes[1].grid(True, alpha=0.3)

    # Critic Loss
    if 'critic_loss' in history:
        axes[2].plot(history['critic_loss'], color='#9b59b6', linewidth=1.5)
        axes[2].set_xlabel('Training Step', fontsize=12)
        axes[2].set_ylabel('Loss', fontsize=12)
        axes[2].set_title('Critic Loss', fontsize=14, fontweight='bold')
        axes[2].grid(True, alpha=0.3)

    plt.suptitle(title, fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()

    return fig


def plot_prediction_interval(actual: np.ndarray,
                            pred_lower: np.ndarray,
                            pred_median: np.ndarray,
                            pred_upper: np.ndarray,
                            title: str = "Prediction Interval",
                            xlabel: str = "Time (hours)",
                            ylabel: str = "Power (MW)",
                            figsize: Tuple[int, int] = (14, 6)):
    """
    绘制预测区间图（置信带）

    Args:
        actual: 实际值
        pred_lower: 下界预测
        pred_median: 中值预测
        pred_upper: 上界预测
        title: 标题
        xlabel/ylabel: 坐标轴标签
        figsize: 图表大小
    """
    fig, ax = plt.subplots(figsize=figsize)

    hours = np.arange(len(actual))

    # 实际值
    ax.plot(hours, actual, 'o-', label='Actual', color='#2c3e50',
            linewidth=2, markersize=4, alpha=0.8)

    # 预测中值
    ax.plot(hours, pred_median, 's--', label='Prediction (Median)',
            color='#e74c3c', linewidth=2, markersize=5)

    # 预测区间阴影
    ax.fill_between(hours, pred_lower, pred_upper,
                     alpha=0.3, color='#3498db', label='90% Confidence Interval')

    # 预测边界
    ax.plot(hours, pred_lower, ':', color='#3498db', linewidth=1.5, alpha=0.6)
    ax.plot(hours, pred_upper, ':', color='#3498db', linewidth=1.5, alpha=0.6)

    ax.set_xlabel(xlabel, fontsize=13, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=13, fontweight='bold')
    ax.set_title(title, fontsize=15, fontweight='bold')
    ax.legend(loc='best', fontsize=11, frameon=True, shadow=True)
    ax.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()

    return fig


def plot_game_convergence(price_history: List[float],
                          convergence_history: List[float],
                          figsize: Tuple[int, int] = (12, 5)):
    """
    绘制博弈收敛过程

    Args:
        price_history: 电价迭代历史
        convergence_history: 收敛误差历史
        figsize: 图表大小
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    iterations = np.arange(len(price_history))

    # 电价迭代
    axes[0].plot(iterations, price_history, 'o-',
                 color='#e67e22', linewidth=2, markersize=6)
    axes[0].axhline(y=price_history[-1], color='r', linestyle='--',
                    linewidth=2, label=f'Equilibrium: {price_history[-1]:.4f}')
    axes[0].set_xlabel('Iteration', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Price (¥/kWh)', fontsize=12, fontweight='bold')
    axes[0].set_title('Price Iteration Process', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)

    # 收敛误差 (skip first iteration where prev_price != current_price initially)
    conv_hist = convergence_history if len(convergence_history) == len(iterations) - 1 else convergence_history[1:]
    axes[1].semilogy(iterations[1:len(conv_hist)+1], conv_hist, 's-',
                     color='#16a085', linewidth=2, markersize=5)
    axes[1].axhline(y=0.01, color='r', linestyle='--',
                    linewidth=2, label='Threshold: 0.01')
    axes[1].set_xlabel('Iteration', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('Convergence Error (log scale)', fontsize=12, fontweight='bold')
    axes[1].set_title('Convergence Error', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3, which='both')

    plt.tight_layout()

    return fig


def plot_follower_response(prices: np.ndarray,
                           p_buy_b: np.ndarray,
                           p_sell_b: np.ndarray,
                           p_buy_c: np.ndarray,
                           p_sell_c: np.ndarray,
                           figsize: Tuple[int, int] = (12, 5)):
    """
    绘制Follower响应曲线（价格弹性）

    Args:
        prices: 电价数组
        p_buy_b/p_sell_b: Follower B购/售电功率
        p_buy_c/p_sell_c: Follower C购/售电功率
        figsize: 图表大小
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Follower B
    axes[0].plot(prices, p_buy_b, 'o-', label='Purchase',
                 color='#3498db', linewidth=2, markersize=5)
    axes[0].plot(prices, p_sell_b, 's-', label='Sale',
                 color='#e74c3c', linewidth=2, markersize=5)
    axes[0].set_xlabel('Price (¥/kWh)', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Power (MW)', fontsize=12, fontweight='bold')
    axes[0].set_title('Follower B Response Curve', fontsize=13, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)

    # Follower C
    axes[1].plot(prices, p_buy_c, 'o-', label='Purchase',
                 color='#3498db', linewidth=2, markersize=5)
    axes[1].plot(prices, p_sell_c, 's-', label='Sale',
                 color='#e74c3c', linewidth=2, markersize=5)
    axes[1].set_xlabel('Price (¥/kWh)', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('Power (MW)', fontsize=12, fontweight='bold')
    axes[1].set_title('Follower C Response Curve', fontsize=13, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    return fig


def plot_schedule_gantt(hours: np.ndarray,
                       loads: np.ndarray,
                       pv_power: np.ndarray,
                       wind_power: np.ndarray,
                       storage_power: np.ndarray,
                       prices: np.ndarray,
                       figsize: Tuple[int, int] = (16, 8)):
    """
    绘制24小时调度Gantt图

    Args:
        hours: 小时数组
        loads: 负荷
        pv_power: 光伏功率
        wind_power: 风电功率
        storage_power: 储能功率
        prices: 电价
        figsize: 图表大小
    """
    fig = plt.figure(figsize=figsize)
    gs = GridSpec(3, 1, height_ratios=[2, 1, 1], hspace=0.3)

    # 功率调度堆叠图
    ax1 = fig.add_subplot(gs[0])

    ax1.fill_between(hours, 0, pv_power, label='PV',
                     color='#f39c12', alpha=0.7)
    ax1.fill_between(hours, pv_power, pv_power + wind_power,
                     label='Wind', color='#3498db', alpha=0.7)

    # 储能（充电为负，放电为正）
    storage_discharge = np.maximum(-storage_power, 0)
    storage_charge = np.maximum(storage_power, 0)

    ax1.fill_between(hours, pv_power + wind_power,
                     pv_power + wind_power + storage_discharge,
                     label='Storage Discharge', color='#2ecc71', alpha=0.7)

    ax1.plot(hours, loads, 'r-', linewidth=3, label='Load', marker='o')

    ax1.set_ylabel('Power (MW)', fontsize=13, fontweight='bold')
    ax1.set_title('24-Hour Dispatch Schedule', fontsize=15, fontweight='bold')
    ax1.legend(loc='upper left', fontsize=10, ncol=2)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(hours[0], hours[-1])

    # 电价曲线
    ax2 = fig.add_subplot(gs[1])
    ax2.plot(hours, prices, 'o-', color='#e74c3c',
             linewidth=2, markersize=5)
    ax2.fill_between(hours, prices, alpha=0.3, color='#e74c3c')
    ax2.set_ylabel('Price (¥/kWh)', fontsize=12, fontweight='bold')
    ax2.set_title('Electricity Price', fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(hours[0], hours[-1])

    # 储能SOC
    ax3 = fig.add_subplot(gs[2])
    # 简化SOC计算
    soc = 0.5 + np.cumsum(-storage_power) / 10.0  # 假设max_energy=10MWh
    soc = np.clip(soc, 0.1, 0.9)

    ax3.plot(hours, soc * 100, 's-', color='#9b59b6',
             linewidth=2, markersize=4)
    ax3.fill_between(hours, soc * 100, alpha=0.3, color='#9b59b6')
    ax3.axhline(y=50, color='gray', linestyle='--', alpha=0.5)
    ax3.set_xlabel('Hour', fontsize=12, fontweight='bold')
    ax3.set_ylabel('SOC (%)', fontsize=12, fontweight='bold')
    ax3.set_title('Battery State of Charge', fontsize=13, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    ax3.set_xlim(hours[0], hours[-1])
    ax3.set_ylim(0, 100)

    plt.tight_layout()

    return fig


def plot_comparison_radar(methods: List[str],
                         metrics: Dict[str, List[float]],
                         figsize: Tuple[int, int] = (10, 10)):
    """
    绘制方法对比雷达图

    Args:
        methods: 方法名称列表
        metrics: 指标字典，如{'cost': [v1, v2, v3], 'voltage': [...]}
        figsize: 图表大小
    """
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='polar')

    # 指标名称
    categories = list(metrics.keys())
    N = len(categories)

    # 角度
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]  # 闭合

    # 颜色
    colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12']

    for i, method in enumerate(methods):
        values = [metrics[cat][i] for cat in categories]
        values += values[:1]  # 闭合

        ax.plot(angles, values, 'o-', linewidth=2,
                label=method, color=colors[i % len(colors)])
        ax.fill(angles, values, alpha=0.15, color=colors[i % len(colors)])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=11)
    ax.set_ylim(0, 100)
    ax.set_title('Method Comparison (Radar Chart)',
                 fontsize=15, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    return fig


def plot_cost_breakdown_pie(cost_components: Dict[str, float],
                            title: str = "Cost Breakdown",
                            figsize: Tuple[int, int] = (10, 8)):
    """
    绘制成本分解饼图

    Args:
        cost_components: 成本组成，如{'Purchase': 100, 'Diesel': 50, ...}
        title: 标题
        figsize: 图表大小
    """
    fig, ax = plt.subplots(figsize=figsize)

    labels = list(cost_components.keys())
    sizes = list(cost_components.values())

    # 颜色
    colors = sns.color_palette('Set2', len(labels))

    # 突出显示最大项
    explode = [0.1 if s == max(sizes) else 0 for s in sizes]

    wedges, texts, autotexts = ax.pie(sizes, explode=explode, labels=labels,
                                       colors=colors, autopct='%1.1f%%',
                                       startangle=90, textprops={'fontsize': 12})

    # 美化百分比文本
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')
        autotext.set_fontsize(11)

    ax.set_title(title, fontsize=15, fontweight='bold', pad=20)

    plt.tight_layout()

    return fig


def plot_comparison_bars(methods: List[str],
                        metric_name: str,
                        values: List[float],
                        errors: Optional[List[float]] = None,
                        figsize: Tuple[int, int] = (10, 6)):
    """
    绘制方法对比柱状图

    Args:
        methods: 方法名称
        metric_name: 指标名称
        values: 指标值
        errors: 误差棒（可选）
        figsize: 图表大小
    """
    fig, ax = plt.subplots(figsize=figsize)

    x = np.arange(len(methods))
    colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12']

    bars = ax.bar(x, values, color=colors[:len(methods)],
                  alpha=0.8, edgecolor='black', linewidth=1.5)

    if errors is not None:
        ax.errorbar(x, values, yerr=errors, fmt='none',
                   ecolor='black', capsize=5, capthick=2)

    # 在柱子上标注数值
    for i, (bar, val) in enumerate(zip(bars, values)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.2f}',
                ha='center', va='bottom', fontsize=11, fontweight='bold')

    ax.set_ylabel(metric_name, fontsize=13, fontweight='bold')
    ax.set_xlabel('Method', fontsize=13, fontweight='bold')
    ax.set_title(f'{metric_name} Comparison', fontsize=15, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()

    return fig


# 辅助函数：生成模拟数据用于演示
def generate_demo_data(num_hours: int = 168):
    """生成演示数据"""
    np.random.seed(42)

    hours = np.arange(num_hours)

    # 负荷（日周期）
    load = 2.0 + 0.5 * np.sin(hours * 2 * np.pi / 24) + np.random.randn(num_hours) * 0.1

    # 光伏（日周期，夜间为0）
    pv = np.maximum(0, 0.6 * np.sin(hours * 2 * np.pi / 24 - np.pi/2) + np.random.randn(num_hours) * 0.05)

    # 风电（随机波动）
    wind = 0.4 + 0.2 * np.sin(hours * 2 * np.pi / 48) + np.random.randn(num_hours) * 0.1
    wind = np.maximum(0, wind)

    return {
        'load': load,
        'pv': pv,
        'wind': wind,
        'hours': hours
    }


# ========== 新增可视化函数（核心功能） ==========

def plot_federated_training(rounds_history: Dict, figsize: Tuple = (16, 10)):
    """
    可视化联邦学习训练过程

    Args:
        rounds_history: {
            'round': [1, 2, ...],
            'client_a_loss': [...],
            'client_b_loss': [...],
            'client_c_loss': [...],
            'global_loss': [...],
            'global_accuracy': [...]
        }
        figsize: 图表大小

    Returns:
        matplotlib figure
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)

    rounds = rounds_history['round']
    colors = ['#e74c3c', '#3498db', '#2ecc71']

    # 子图1: 各客户端本地训练损失
    ax = axes[0, 0]
    ax.plot(rounds, rounds_history['client_a_loss'],
            color=colors[0], linewidth=2.5, marker='o', label='Client A (IEEE 33)')
    ax.plot(rounds, rounds_history['client_b_loss'],
            color=colors[1], linewidth=2.5, marker='s', label='Client B (IEEE 13)')
    ax.plot(rounds, rounds_history['client_c_loss'],
            color=colors[2], linewidth=2.5, marker='^', label='Client C (CIGRE)')
    ax.set_xlabel('Communication Round', fontsize=12, fontweight='bold')
    ax.set_ylabel('Local Training Loss', fontsize=12, fontweight='bold')
    ax.set_title('Client Local Training Loss', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # 子图2: 全局模型聚合损失
    ax = axes[0, 1]
    ax.plot(rounds, rounds_history['global_loss'],
            color='#9b59b6', linewidth=3, marker='D', markersize=8, label='Global Model')
    ax.set_xlabel('Communication Round', fontsize=12, fontweight='bold')
    ax.set_ylabel('Global Loss', fontsize=12, fontweight='bold')
    ax.set_title('Federated Aggregation: Global Loss', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # 子图3: 全局准确率
    ax = axes[1, 0]
    ax.plot(rounds, rounds_history['global_accuracy'],
            color='#16a085', linewidth=3, marker='*', markersize=10, label='Global Accuracy')
    ax.set_xlabel('Communication Round', fontsize=12, fontweight='bold')
    ax.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    ax.set_title('Global Model Accuracy', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 100])

    # 子图4: FedAvg权重分布（最后一轮）
    ax = axes[1, 1]
    clients = ['Client A\n(IEEE 33)', 'Client B\n(IEEE 13)', 'Client C\n(CIGRE)']
    weights = [rounds_history.get('final_weight_a', 0.4),
               rounds_history.get('final_weight_b', 0.35),
               rounds_history.get('final_weight_c', 0.25)]
    bars = ax.bar(clients, weights, color=colors, edgecolor='black', linewidth=2, alpha=0.8)
    ax.set_ylabel('Aggregation Weight', fontsize=12, fontweight='bold')
    ax.set_title('FedAvg Aggregation Weights', fontsize=14, fontweight='bold')
    ax.set_ylim([0, 0.6])
    ax.grid(True, alpha=0.3, axis='y')

    # 标注权重值
    for bar, weight in zip(bars, weights):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{weight:.2%}',
                ha='center', va='bottom', fontsize=12, fontweight='bold')

    plt.tight_layout()
    return fig


def plot_f_shield_validation(validation_results: Dict, figsize: Tuple = (14, 10)):
    """
    可视化F-Shield安全护盾校验过程

    Args:
        validation_results: {
            'iterations': [1, 2, ...],
            'violations': [5, 3, 1, 0, ...],
            'corrected_actions': [...],
            'voltage_before': [...],
            'voltage_after': [...],
            'success_rate': 0.95
        }
        figsize: 图表大小

    Returns:
        matplotlib figure
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)

    iterations = validation_results['iterations']

    # 子图1: 违约次数随迭代变化
    ax = axes[0, 0]
    ax.plot(iterations, validation_results['violations'],
            color='#e74c3c', linewidth=2.5, marker='o', markersize=8)
    ax.fill_between(iterations, validation_results['violations'], alpha=0.3, color='#e74c3c')
    ax.set_xlabel('Game Iteration', fontsize=12, fontweight='bold')
    ax.set_ylabel('Number of Violations', fontsize=12, fontweight='bold')
    ax.set_title('F-Shield: Constraint Violations Detected', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)

    # 子图2: 修正动作数量
    ax = axes[0, 1]
    ax.bar(iterations, validation_results['corrected_actions'],
           color='#f39c12', edgecolor='black', linewidth=1.5, alpha=0.7)
    ax.set_xlabel('Game Iteration', fontsize=12, fontweight='bold')
    ax.set_ylabel('Corrected Actions', fontsize=12, fontweight='bold')
    ax.set_title('F-Shield: Action Corrections', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')

    # 子图3: 电压修正前后对比（示例节点）
    ax = axes[1, 0]
    nodes = np.arange(len(validation_results['voltage_before']))
    ax.scatter(nodes, validation_results['voltage_before'],
              color='#e74c3c', marker='x', s=100, label='Before Correction', alpha=0.7)
    ax.scatter(nodes, validation_results['voltage_after'],
              color='#2ecc71', marker='o', s=80, label='After Correction', alpha=0.7)
    ax.axhline(y=0.95, color='red', linestyle='--', linewidth=2, label='Min Limit (0.95 p.u.)')
    ax.axhline(y=1.05, color='red', linestyle='--', linewidth=2, label='Max Limit (1.05 p.u.)')
    ax.set_xlabel('Bus Node', fontsize=12, fontweight='bold')
    ax.set_ylabel('Voltage (p.u.)', fontsize=12, fontweight='bold')
    ax.set_title('Voltage Correction by F-Shield', fontsize=14, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0.9, 1.1])

    # 子图4: 成功率指标卡片
    ax = axes[1, 1]
    success_rate = validation_results['success_rate'] * 100
    ax.text(0.5, 0.5, f"{success_rate:.1f}%",
            ha='center', va='center', fontsize=60, fontweight='bold', color='#27ae60')
    ax.set_title('F-Shield Validation Success Rate', fontsize=14, fontweight='bold')
    ax.axis('off')

    plt.tight_layout()
    return fig


def plot_opf_results(opf_results: Dict, figsize: Tuple = (16, 6)):
    """
    可视化OPF校核结果

    Args:
        opf_results: {
            'bus_voltages': [...],
            'line_loading': [...],
            'converged': True,
            'objective_value': 1234.56,
            'bus_names': [...]
        }
        figsize: 图表大小

    Returns:
        matplotlib figure
    """
    fig, axes = plt.subplots(1, 3, figsize=figsize)

    # 子图1: 节点电压分布
    ax = axes[0]
    bus_idx = np.arange(len(opf_results['bus_voltages']))
    voltages = opf_results['bus_voltages']

    colors_v = ['#2ecc71' if 0.95 <= v <= 1.05 else '#e74c3c' for v in voltages]
    ax.bar(bus_idx, voltages, color=colors_v, edgecolor='black', linewidth=1, alpha=0.7)
    ax.axhline(y=0.95, color='red', linestyle='--', linewidth=2, label='Lower Limit')
    ax.axhline(y=1.05, color='red', linestyle='--', linewidth=2, label='Upper Limit')
    ax.axhline(y=1.0, color='blue', linestyle='-', linewidth=1.5, alpha=0.5, label='Nominal')
    ax.set_xlabel('Bus Index', fontsize=12, fontweight='bold')
    ax.set_ylabel('Voltage (p.u.)', fontsize=12, fontweight='bold')
    ax.set_title('OPF: Bus Voltages', fontsize=14, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim([0.9, 1.1])

    # 子图2: 线路负载率
    ax = axes[1]
    line_idx = np.arange(len(opf_results['line_loading']))
    loading = opf_results['line_loading']

    colors_l = ['#2ecc71' if ld <= 100 else '#e74c3c' for ld in loading]
    ax.bar(line_idx, loading, color=colors_l, edgecolor='black', linewidth=1, alpha=0.7)
    ax.axhline(y=100, color='red', linestyle='--', linewidth=2, label='Capacity (100%)')
    ax.set_xlabel('Line Index', fontsize=12, fontweight='bold')
    ax.set_ylabel('Loading (%)', fontsize=12, fontweight='bold')
    ax.set_title('OPF: Line Loading', fontsize=14, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')

    # 子图3: OPF状态指标
    ax = axes[2]
    status = 'CONVERGED' if opf_results['converged'] else 'FAILED'
    color_status = '#27ae60' if opf_results['converged'] else '#c0392b'

    ax.text(0.5, 0.7, status,
            ha='center', va='center', fontsize=36, fontweight='bold', color=color_status)
    ax.text(0.5, 0.3, f"Objective: ${opf_results['objective_value']:.2f}",
            ha='center', va='center', fontsize=16, fontweight='bold', color='#34495e')
    ax.set_title('OPF Convergence Status', fontsize=14, fontweight='bold')
    ax.axis('off')

    plt.tight_layout()
    return fig


def plot_ablation_study(ablation_results: Dict, figsize: Tuple = (14, 6)):
    """
    可视化消融实验结果

    Args:
        ablation_results: {
            'configs': ['Full', 'No SAC', 'No Quantile', 'No F-Shield'],
            'cost': [100, 115, 110, 105],
            'convergence_time': [5, 10, 6, 7],
            'safety_violations': [0, 2, 1, 5]
        }
        figsize: 图表大小

    Returns:
        matplotlib figure
    """
    fig, axes = plt.subplots(1, 3, figsize=figsize)

    configs = ablation_results['configs']
    x = np.arange(len(configs))
    width = 0.6

    colors = ['#27ae60', '#e74c3c', '#f39c12', '#3498db']

    # 子图1: 成本对比
    ax = axes[0]
    bars = ax.bar(x, ablation_results['cost'], width,
                  color=colors, edgecolor='black', linewidth=2, alpha=0.8)
    ax.set_ylabel('Total Cost ($)', fontsize=12, fontweight='bold')
    ax.set_title('Ablation Study: Cost', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(configs, rotation=15, ha='right', fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')

    # 标注数值
    for bar, val in zip(bars, ablation_results['cost']):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'${val:.0f}',
                ha='center', va='bottom', fontsize=10, fontweight='bold')

    # 子图2: 收敛时间对比
    ax = axes[1]
    bars = ax.bar(x, ablation_results['convergence_time'], width,
                  color=colors, edgecolor='black', linewidth=2, alpha=0.8)
    ax.set_ylabel('Convergence Time (s)', fontsize=12, fontweight='bold')
    ax.set_title('Ablation Study: Convergence Speed', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(configs, rotation=15, ha='right', fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')

    # 标注数值
    for bar, val in zip(bars, ablation_results['convergence_time']):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.1f}s',
                ha='center', va='bottom', fontsize=10, fontweight='bold')

    # 子图3: 安全违约次数
    ax = axes[2]
    bars = ax.bar(x, ablation_results['safety_violations'], width,
                  color=colors, edgecolor='black', linewidth=2, alpha=0.8)
    ax.set_ylabel('Safety Violations', fontsize=12, fontweight='bold')
    ax.set_title('Ablation Study: Safety', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(configs, rotation=15, ha='right', fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')

    # 标注数值
    for bar, val in zip(bars, ablation_results['safety_violations']):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(val)}',
                ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.tight_layout()
    return fig


def plot_closed_loop_iteration(iteration_history: Dict, figsize: Tuple = (16, 10)):
    """
    可视化闭环迭代过程（预测→博弈→执行→反馈）

    Args:
        iteration_history: {
            'hours': [0, 1, 2, ...],
            'predicted': [...],
            'actual': [...],
            'game_price': [...],
            'prediction_error': [...]
        }
        figsize: 图表大小

    Returns:
        matplotlib figure
    """
    fig, axes = plt.subplots(3, 1, figsize=figsize)

    hours = iteration_history['hours']

    # 子图1: 预测 vs 实际
    ax = axes[0]
    ax.plot(hours, iteration_history['predicted'],
            color='#3498db', linewidth=2.5, marker='o', markersize=6, label='Predicted', alpha=0.8)
    ax.plot(hours, iteration_history['actual'],
            color='#e74c3c', linewidth=2.5, marker='s', markersize=6, label='Actual', alpha=0.8)
    ax.fill_between(hours, iteration_history['predicted'], iteration_history['actual'],
                     alpha=0.2, color='gray')
    ax.set_ylabel('Load (MW)', fontsize=12, fontweight='bold')
    ax.set_title('Closed-Loop: Prediction vs Actual', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    # 子图2: 博弈电价调整
    ax = axes[1]
    ax.plot(hours, iteration_history['game_price'],
            color='#2ecc71', linewidth=3, marker='D', markersize=7, label='Electricity Price')
    ax.set_ylabel('Price ($/kWh)', fontsize=12, fontweight='bold')
    ax.set_title('Closed-Loop: Game Price Adjustment', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    # 子图3: 预测误差演化
    ax = axes[2]
    ax.bar(hours, iteration_history['prediction_error'],
           color='#f39c12', edgecolor='black', linewidth=1.5, alpha=0.7, label='Prediction Error')
    ax.axhline(y=0, color='black', linestyle='-', linewidth=1)
    ax.set_xlabel('Hour', fontsize=12, fontweight='bold')
    ax.set_ylabel('Error (MW)', fontsize=12, fontweight='bold')
    ax.set_title('Closed-Loop: Prediction Error Feedback', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    return fig
