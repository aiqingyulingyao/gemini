"""A网购电理论分析"""
import json
import numpy as np

print("=" * 80)
print("A网外部购电理论分析")
print("=" * 80)

# 从game_summary读取数据
with open('visualization_results/game/game_summary.json', 'r') as f:
    summary = json.load(f)

# 从detailed_b_network_data读取B网购售电
with open('visualization_results/game/detailed_b_network_data.json', 'r') as f:
    b_data = json.load(f)

load_a = summary['network_A']['avg_load']
load_b = summary['network_B']['avg_load']
load_c = summary['network_C']['avg_load']
total_load = summary['total']['avg_load']

# B网从A购电
b_network = b_data['network_b']
b_purchase = np.mean([h['P_buy'] for h in b_network])
b_sale = np.mean([h['P_sell'] for h in b_network])
b_net_purchase = b_purchase - b_sale

print("\n【当前状态】")
print("-" * 80)
print(f"A网平均负荷: {load_a:.4f} MW (44%)")
print(f"B网平均负荷: {load_b:.4f} MW (38%)")
print(f"C网平均负荷: {load_c:.4f} MW (18%)")
print(f"总负荷: {total_load:.4f} MW")

print(f"\nB网从A购电: {b_net_purchase:.4f} MW")
print(f"C网从A购电: 约0.02-0.05 MW (估算)")

print("\n【A网DER配置】")
print("-" * 80)
print("光伏: 0.90 MW (3个单元: 0.25+0.40+0.25)")
print("风电: 0.50 MW")
print("储能: 0.75 MW / 1.50 MWh")
print("总DER峰值: 2.15 MW")

# 考虑时变性
pv_capacity_factor = 0.18  # 光伏容量系数（24小时平均）
wind_capacity_factor = 0.30  # 风电容量系数
storage_discharge_avg = 0.30  # 储能平均放电

der_avg = 0.90 * pv_capacity_factor + 0.50 * wind_capacity_factor + storage_discharge_avg
print(f"\nDER平均出力: {der_avg:.4f} MW")
print(f"  光伏平均: {0.90 * pv_capacity_factor:.4f} MW")
print(f"  风电平均: {0.50 * wind_capacity_factor:.4f} MW")
print(f"  储能平均放电: {storage_discharge_avg:.4f} MW")

print("\n【A网能量平衡】")
print("-" * 80)
a_supply_to_bc = b_net_purchase + 0.03  # B网购电 + C网购电(估算)
a_total_demand = load_a + a_supply_to_bc

print(f"A网自身负荷: {load_a:.4f} MW")
print(f"向B/C供电: {a_supply_to_bc:.4f} MW")
print(f"A网总需求: {a_total_demand:.4f} MW")
print(f"A网DER供给: {der_avg:.4f} MW")
print(f"能量缺口: {a_total_demand - der_avg:+.4f} MW")

if a_total_demand > der_avg:
    print("\n[结论] A网需要外部购电")
else:
    print("\n[结论] A网DER过剩，不需要外部购电")

print("\n" + "=" * 80)
print("让A网产生外部购电的方案")
print("=" * 80)

print("""
方案1: 降低A网DER容量（推荐）
  目标: DER平均出力 < A网总需求
  
  当前: DER平均 = 0.612 MW, 需求 = 0.930 MW
  缺口: -0.318 MW (DER过剩)
  
  调整策略:
  - 降低光伏: 0.90 -> 0.60 MW (-33%)
  - 降低风电: 0.50 -> 0.35 MW (-30%)
  - 降低储能: 0.75 -> 0.50 MW (-33%)
  
  预期DER平均: 0.60*0.18 + 0.35*0.30 + 0.20 = 0.413 MW
  预期缺口: 0.930 - 0.413 = +0.517 MW (需要购电)

方案2: 提升A网负荷分配
  目标: 增加A网负荷
  
  当前: 44%
  调整: 44% -> 52% (+18%)
  
  预期负荷: 2.024 * 0.52 = 1.052 MW
  预期缺口: 1.092 - 0.612 = +0.480 MW (需要购电)
  
  同时调整B/C:
  - B网: 38% -> 32% (-16%)
  - C网: 18% -> 16% (-11%)

方案3: 组合调整（最优）
  - A网负荷: 44% -> 48% (+9%)
  - A网光伏: 0.90 -> 0.65 MW (-28%)
  - A网风电: 0.50 -> 0.40 MW (-20%)
  
  预期负荷: 2.024 * 0.48 = 0.972 MW
  预期DER: 0.65*0.18 + 0.40*0.30 + 0.30 = 0.537 MW
  预期缺口: 1.012 - 0.537 = +0.475 MW (需要购电)

推荐: 方案1（最简单，只降低A网DER）
""")

print("=" * 80)

