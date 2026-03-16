"""深度分析最新训练结果 - 2025/10/21 18:02"""
import json
import numpy as np

print("=" * 80)
print("最新训练结果分析 (2025/10/21 18:02)")
print("=" * 80)

# 读取最新数据
with open('visualization_results/game/detailed_b_network_data.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

b_data = data['network_b']

# 提取数据
hours = [h['hour'] for h in b_data]
p_buy = np.array([h['P_buy'] for h in b_data])
p_sell = np.array([h['P_sell'] for h in b_data])
net = p_buy - p_sell
pv = np.array([h['pv'] for h in b_data])
wind = np.array([h['wind'] for h in b_data])
storage = np.array([h['storage'] for h in b_data])
load = np.array([h['load'] for h in b_data])

# 储能分析
storage_discharge = np.maximum(-storage, 0)  # 放电（正值）
storage_charge = np.maximum(storage, 0)      # 充电（正值）

# 总发电
total_gen = pv + wind + storage_discharge

print("\n【关键数据】")
print("-" * 80)
print(f"B网平均负荷:     {load.mean():.4f} MW")
print(f"B网平均光伏:     {pv.mean():.4f} MW")
print(f"B网平均风电:     {wind.mean():.4f} MW")
print(f"B网平均储能放电: {storage_discharge.mean():.4f} MW")
print(f"B网平均总发电:   {total_gen.mean():.4f} MW")
print(f"能量缺口/盈余:   {(load - total_gen).mean():.4f} MW")

print(f"\n平均购电:        {p_buy.mean():.6f} MW")
print(f"平均售电:        {p_sell.mean():.6f} MW")
print(f"平均净购:        {net.mean():.6f} MW")
print(f"净购>0时段:      {(net > 0).sum()}/24")

print("\n【配置验证】")
print("-" * 80)

# 预期值
expected_load = 0.58 * 0.38  # 0.2204 MW
actual_load = load.mean()
load_diff = abs(actual_load - expected_load)

print(f"预期B网负荷: {expected_load:.4f} MW (38%)")
print(f"实际B网负荷: {actual_load:.4f} MW")
print(f"差异:        {load_diff:.4f} MW ({load_diff/expected_load*100:.1f}%)")

if load_diff < 0.01:
    print("[OK] 负荷配置已生效！")
else:
    print(f"[警告] 负荷配置未完全生效")
    if abs(actual_load - 0.145) < 0.01:
        print("       这仍然是旧的32%配置")
    elif abs(actual_load - 0.186) < 0.01:
        print("       这是中间的32%配置（未放大）")

# 检查DER容量
print(f"\n光伏峰值: {pv.max():.4f} MW (预期~0.20 MW)")
print(f"风电峰值: {wind.max():.4f} MW (预期~0.30 MW)")

print("\n【能量平衡分析】")
print("-" * 80)

if total_gen.mean() > load.mean():
    surplus = total_gen.mean() - load.mean()
    surplus_pct = surplus / load.mean() * 100
    print(f"状态: 盈余")
    print(f"盈余量: {surplus:.4f} MW ({surplus_pct:.1f}%)")
    print(f"结论: DER发电 > 负荷，导致净售电")
else:
    deficit = load.mean() - total_gen.mean()
    deficit_pct = deficit / load.mean() * 100
    print(f"状态: 缺口")
    print(f"缺口量: {deficit:.4f} MW ({deficit_pct:.1f}%)")
    print(f"结论: 负荷 > DER发电，应该有购电")

print("\n【逐时段详细分析】")
print("-" * 80)
print("时段 | 负荷   | 光伏   | 风电   | 储能放 | 总发电 | 缺口   | 购电     | 售电     | 净购")
print("-" * 100)

for i in range(24):
    deficit = load[i] - total_gen[i]
    print(f"{i:2d}   | {load[i]:.4f} | {pv[i]:.4f} | {wind[i]:.4f} | "
          f"{storage_discharge[i]:.4f} | {total_gen[i]:.4f} | {deficit:+.4f} | "
          f"{p_buy[i]:.6f} | {p_sell[i]:.6f} | {net[i]:+.6f}")

print("\n" + "=" * 80)
print("问题诊断")
print("=" * 80)

if (net > 0).sum() == 0:
    print("""
[核心问题] 全天24小时都是净售电！

可能原因:
1. 负荷配置仍未生效 (实际0.108 MW vs 预期0.220 MW)
2. LOAD_SCALE_FACTOR可能仍在起作用
3. 数据分配逻辑可能有问题

建议检查:
1. train_complete_system.py中的负荷数据来源
2. NetworkDataAllocator是否正确读取了config.yaml
3. 是否有其他地方覆盖了负荷数据
""")
else:
    print(f"""
[OK] 有{(net > 0).sum()}个时段出现净购电！
购电时段: {[i for i in range(24) if net[i] > 0]}
""")

print("=" * 80)

