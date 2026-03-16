"""
储能专项调度可视化模块
生成储能充放电、SOC状态、可再生能源出力的详细分析图表
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False


def plot_storage_schedule(storage_data, save_path):
    """
    绘制储能专项调度分析图（3子图布局）
    
    参数:
        storage_data: dict，包含以下键：
            - storage_b: np.array[24]，网络B储能功率（MW）
            - storage_c: np.array[24]，网络C储能功率（MW）
            - prices: np.array[24]，批发电价（元/kWh）
            - soc_b: np.array[24]，网络B SOC状态
            - pv: np.array[24]，光伏出力（MW）
            - wind: np.array[24]，风电出力（MW）
        save_path: str，图表保存路径
    """
    # 提取数据
    storage_b = storage_data['storage_b']
    storage_c = storage_data['storage_c']
    storage_total = storage_b + storage_c
    prices = storage_data['prices']
    soc_b = storage_data['soc_b']
    pv = storage_data['pv']
    wind = storage_data['wind']
    
    hours = np.arange(24)
    
    # 创建3子图布局
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
    
    # ===== 子图1：储能功率 + 电价叠加 =====
    ax1_twin = ax1.twinx()
    
    # 储能功率柱状图（充电正值，放电负值）
    colors = ['#2ECC71' if x > 0 else '#E74C3C' for x in storage_total]
    ax1.bar(hours, storage_total, width=0.8, color=colors, alpha=0.7, 
            edgecolor='black', linewidth=0.5, label='储能功率')
    
    # 添加零线
    ax1.axhline(y=0, color='black', linestyle='-', linewidth=1.5, alpha=0.8)
    
    # 电价曲线（右轴）
    ax1_twin.plot(hours, prices, 'o-', color='#3498DB', linewidth=2.5, 
                  markersize=6, label='批发电价', zorder=10)
    
    # 标注峰谷时段
    peak_hours = np.argsort(prices)[-3:]  # 前3个峰值
    valley_hours = np.argsort(prices)[:3]  # 前3个谷值
    
    for h in peak_hours:
        ax1_twin.scatter(h, prices[h], s=150, c='red', marker='^', 
                        edgecolors='black', linewidths=1.5, zorder=15, alpha=0.8)
    for h in valley_hours:
        ax1_twin.scatter(h, prices[h], s=150, c='green', marker='v', 
                        edgecolors='black', linewidths=1.5, zorder=15, alpha=0.8)
    
    # 设置
    ax1.set_ylabel('储能功率 (MW)', fontsize=12, fontweight='bold')
    ax1_twin.set_ylabel('电价 (元/kWh)', fontsize=12, fontweight='bold', color='#3498DB')
    ax1.set_title('储能充放电调度与电价关系\n(充电>0, 放电<0)', 
                 fontsize=14, fontweight='bold', pad=15)
    ax1.grid(True, alpha=0.3, axis='y')
    ax1.legend(loc='upper left', fontsize=10)
    ax1_twin.legend(loc='upper right', fontsize=10)
    ax1_twin.tick_params(axis='y', labelcolor='#3498DB')
    
    # 添加峰谷标注
    ax1.text(0.02, 0.98, '△ 电价峰值时段', transform=ax1.transAxes, 
            fontsize=9, verticalalignment='top', color='red', fontweight='bold')
    ax1.text(0.02, 0.92, '▽ 电价谷值时段', transform=ax1.transAxes, 
            fontsize=9, verticalalignment='top', color='green', fontweight='bold')
    
    # ===== 子图2：SOC状态曲线 =====
    ax2.plot(hours, soc_b * 100, 'o-', color='#9B59B6', linewidth=2.5, 
            markersize=7, label='网络B SOC', markerfacecolor='white', 
            markeredgewidth=2)
    
    # SOC安全区间
    ax2.axhspan(10, 20, alpha=0.15, color='red', label='低SOC警戒区')
    ax2.axhspan(80, 90, alpha=0.15, color='orange', label='高SOC警戒区')
    ax2.axhspan(40, 60, alpha=0.1, color='green', label='理想SOC区间')
    
    # 目标SOC线
    ax2.axhline(y=50, color='green', linestyle='--', linewidth=1.5, alpha=0.6)
    
    ax2.set_ylabel('SOC (%)', fontsize=12, fontweight='bold')
    ax2.set_title('储能SOC状态演化', fontsize=14, fontweight='bold', pad=15)
    ax2.set_ylim(0, 100)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='best', fontsize=9, ncol=2)
    
    # ===== 子图3：可再生能源出力 =====
    # 堆叠面积图
    ax3.fill_between(hours, 0, pv, label='光伏出力', color='#F39C12', alpha=0.7)
    ax3.fill_between(hours, pv, pv + wind, label='风电出力', color='#3498DB', alpha=0.6)
    
    # 总可再生能源曲线
    total_re = pv + wind
    ax3.plot(hours, total_re, 'k-', linewidth=2, label='可再生能源总计', zorder=10)
    
    ax3.set_xlabel('时间 (h)', fontsize=12, fontweight='bold')
    ax3.set_ylabel('功率 (MW)', fontsize=12, fontweight='bold')
    ax3.set_title('可再生能源出力分布', fontsize=14, fontweight='bold', pad=15)
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc='upper left', fontsize=10)
    ax3.set_xlim(-0.5, 23.5)
    ax3.set_xticks(range(0, 25, 2))
    
    # 统计信息文本
    charge_hours = (storage_total > 0.01).sum()
    discharge_hours = (storage_total < -0.01).sum()
    total_charge = np.sum(storage_total[storage_total > 0])
    total_discharge = -np.sum(storage_total[storage_total < 0])
    pv_energy = np.sum(pv)
    wind_energy = np.sum(wind)
    
    stats_text = (
        f'储能统计:\n'
        f'  充电时段: {charge_hours}h, 充电量: {total_charge:.2f}MWh\n'
        f'  放电时段: {discharge_hours}h, 放电量: {total_discharge:.2f}MWh\n'
        f'  循环次数: {min(charge_hours, discharge_hours)}\n'
        f'可再生能源:\n'
        f'  光伏总量: {pv_energy:.2f}MWh\n'
        f'  风电总量: {wind_energy:.2f}MWh'
    )
    
    fig.text(0.99, 0.02, stats_text, fontsize=9, family='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
            verticalalignment='bottom', horizontalalignment='right')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    return {
        'charge_hours': charge_hours,
        'discharge_hours': discharge_hours,
        'total_charge_mwh': total_charge,
        'total_discharge_mwh': total_discharge,
        'pv_energy_mwh': pv_energy,
        'wind_energy_mwh': wind_energy
    }


if __name__ == "__main__":
    # 测试代码
    print("储能可视化模块测试")
    
    # 生成模拟数据
    np.random.seed(42)
    hours = 24
    
    test_data = {
        'storage_b': np.sin(np.linspace(0, 2*np.pi, hours)) * 0.3,
        'storage_c': np.cos(np.linspace(0, 2*np.pi, hours)) * 0.1,
        'prices': 0.25 + 0.05 * np.sin(np.linspace(0, 2*np.pi, hours)),
        'soc_b': 0.5 + 0.2 * np.sin(np.linspace(0, 2*np.pi, hours)),
        'pv': np.maximum(0, np.sin(np.linspace(-np.pi/2, 3*np.pi/2, hours))) * 0.8,
        'wind': 0.05 + 0.03 * np.random.randn(hours)
    }
    
    result = plot_storage_schedule(test_data, 'test_storage_schedule.png')
    print(f"测试完成，生成图表: test_storage_schedule.png")
    print(f"统计结果: {result}")

