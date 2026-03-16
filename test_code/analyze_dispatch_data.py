"""
分析调度数据 - 诊断方案A效果
"""
import json
import numpy as np

# 读取博弈结果（如果有保存）
try:
    with open('visualization_results/game/game_input_predictions.json', 'r') as f:
        pred_data = json.load(f)
    
    print("="*60)
    print("预测数据分析")
    print("="*60)
    print(f"\n负荷预测（中值）:")
    load_median = pred_data['load']['median']
    print(f"  均值: {np.mean(load_median):.3f} MW")
    print(f"  峰值: {max(load_median):.3f} MW (第{load_median.index(max(load_median))}时)")
    print(f"  谷值: {min(load_median):.3f} MW (第{load_median.index(min(load_median))}时)")
    
    print(f"\n光伏预测（中值）:")
    pv_median = pred_data['pv']['median']
    print(f"  日间均值: {np.mean([pv_median[i] for i in range(6, 19)]):.3f} MW")
    print(f"  峰值: {max(pv_median):.3f} MW (第{pv_median.index(max(pv_median))}时)")
    
    print(f"\n风电预测（中值）:")
    wind_median = pred_data['wind']['median']
    print(f"  均值: {np.mean(wind_median):.3f} MW")
    print(f"  范围: [{min(wind_median):.3f}, {max(wind_median):.3f}] MW")
    
except Exception as e:
    print(f"无法读取预测数据: {e}")

# 现在模拟单个时段的Follower响应，对比优化前后
print("\n" + "="*60)
print("单时段Follower响应测试")
print("="*60)

import sys
sys.path.append('.')
from game_layer.follower_optimizer import FollowerBOptimizer, FollowerCOptimizer

# 创建优化器（使用新参数）
follower_b = FollowerBOptimizer()
follower_c = FollowerCOptimizer()

# 测试场景1：高负荷+低光伏（晚高峰）
print("\n【场景1：晚高峰 18时】")
print("  电价: 0.28 元/kWh")
print("  负荷: 0.15 MW (B网25%), 0.09 MW (C网15%)")
print("  光伏: 0 MW, 风电: 0.05 MW")

result_b = follower_b.optimize(
    price=0.28,
    load=0.15,
    pv_pred=(0, 0, 0),
    wind_pred=(0.045, 0.05, 0.055),
    soc_init=0.5
)

result_c = follower_c.optimize(
    price=0.28,
    load=0.09,
    pv_pred=(0, 0, 0),
    soc_init=0.5
)

print(f"\n网络B响应:")
print(f"  可行性: {result_b['feasible']}")
print(f"  购电: {result_b.get('P_buy', 0):.4f} MW")
print(f"  售电: {result_b.get('P_sell', 0):.4f} MW")
print(f"  柴油: {result_b.get('P_diesel', 0):.4f} MW")
print(f"  储能: {result_b.get('P_storage', 0):.4f} MW (正=充电, 负=放电)")
print(f"  光伏: {result_b.get('P_pv', 0):.4f} MW")
print(f"  风电: {result_b.get('P_wind', 0):.4f} MW")
print(f"  成本: {result_b.get('cost', 0):.4f} 元")

print(f"\n网络C响应:")
print(f"  可行性: {result_c['feasible']}")
print(f"  购电: {result_c.get('P_buy', 0):.4f} MW")
print(f"  售电: {result_c.get('P_sell', 0):.4f} MW")
print(f"  储能: {result_c.get('P_storage', 0):.4f} MW")
print(f"  EV: {result_c.get('P_ev', 0):.4f} MW")
print(f"  光伏: {result_c.get('P_pv', 0):.4f} MW")
print(f"  成本: {result_c.get('cost', 0):.4f} 元")

# 测试场景2：低负荷+高光伏（中午）
print("\n" + "-"*60)
print("【场景2：中午光伏大发 12时】")
print("  电价: 0.27 元/kWh")
print("  负荷: 0.10 MW (B网), 0.06 MW (C网)")
print("  光伏: 0.85 MW (峰值), 风电: 0.02 MW")

result_b2 = follower_b.optimize(
    price=0.27,
    load=0.10,
    pv_pred=(0.76, 0.85, 0.94),
    wind_pred=(0.015, 0.02, 0.025),
    soc_init=0.5
)

result_c2 = follower_c.optimize(
    price=0.27,
    load=0.06,
    pv_pred=(0.76, 0.85, 0.94),
    soc_init=0.5
)

print(f"\n网络B响应:")
print(f"  购电: {result_b2.get('P_buy', 0):.4f} MW")
print(f"  柴油: {result_b2.get('P_diesel', 0):.4f} MW")
print(f"  储能: {result_b2.get('P_storage', 0):.4f} MW (应该充电>0)")
print(f"  光伏: {result_b2.get('P_pv', 0):.4f} MW / {0.85:.4f} MW可用")
print(f"  风电: {result_b2.get('P_wind', 0):.4f} MW")

print(f"\n网络C响应:")
print(f"  购电: {result_c2.get('P_buy', 0):.4f} MW")
print(f"  储能: {result_c2.get('P_storage', 0):.4f} MW (应该充电>0)")
print(f"  光伏: {result_c2.get('P_pv', 0):.4f} MW / {0.85:.4f} MW可用")

# 测试场景3：低电价时段（凌晨）
print("\n" + "-"*60)
print("【场景3：凌晨低电价 2时】")
print("  电价: 0.26 元/kWh (谷期)")
print("  负荷: 0.05 MW (B网), 0.03 MW (C网)")
print("  光伏: 0 MW, 风电: 0.07 MW")

result_b3 = follower_b.optimize(
    price=0.26,
    load=0.05,
    pv_pred=(0, 0, 0),
    wind_pred=(0.063, 0.07, 0.077),
    soc_init=0.3  # 低SOC
)

result_c3 = follower_c.optimize(
    price=0.26,
    load=0.03,
    pv_pred=(0, 0, 0),
    soc_init=0.3
)

print(f"\n网络B响应:")
print(f"  购电: {result_b3.get('P_buy', 0):.4f} MW")
print(f"  储能: {result_b3.get('P_storage', 0):.4f} MW (低价应充电>0)")
print(f"  风电: {result_b3.get('P_wind', 0):.4f} MW")

print(f"\n网络C响应:")
print(f"  购电: {result_c3.get('P_buy', 0):.4f} MW")
print(f"  储能: {result_c3.get('P_storage', 0):.4f} MW (低价应充电>0)")

print("\n" + "="*60)
print("诊断总结")
print("="*60)
print("关键指标:")
print("1. 储能是否在低价时充电、高价时放电？")
print("2. 可再生能源利用率是否接近100%？")
print("3. 燃气是否在晚高峰时使用？")
print("="*60)

