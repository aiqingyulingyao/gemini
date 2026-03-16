"""深度分析最新训练结果"""
import json
import numpy as np

# 读取B网详细数据
with open('visualization_results/game/detailed_b_network_data.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

b_data = data['network_b']

# 提取数据
p_buy = np.array([h['P_buy'] for h in b_data])
p_sell = np.array([h['P_sell'] for h in b_data])
net = p_buy - p_sell
pv = np.array([h['pv'] for h in b_data])
wind = np.array([h['wind'] for h in b_data])
storage = np.array([h['storage'] for h in b_data])
load = np.array([h['load'] for h in b_data])

# 储能放电（负值表示放电，转为正值表示发电）
storage_discharge = np.maximum(-storage, 0)
storage_charge = np.maximum(storage, 0)

# 总发电
total_gen = pv + wind + storage_discharge

print("=" * 80)
print("最新训练结果 - B网能量平衡分析")
print("=" * 80)

print("\n1. 购售电情况:")
print(f"  平均购电:   {p_buy.mean():.6f} MW")
print(f"  平均售电:   {p_sell.mean():.6f} MW")
print(f"  平均净购:   {net.mean():.6f} MW")
print(f"  净购>0时段: {(net > 0).sum()}/24")
print(f"  最大购电:   {p_buy.max():.6f} MW (时段{p_buy.argmax()})")

if (net > 0).sum() == 0:
    print("\n  [问题] 仍然全天净售电！")

print("\n2. 能量平衡:")
print(f"  平均负荷:       {load.mean():.4f} MW")
print(f"  平均光伏:       {pv.mean():.4f} MW")
print(f"  平均风电:       {wind.mean():.4f} MW")
print(f"  平均储能放电:   {storage_discharge.mean():.4f} MW")
print(f"  平均储能充电:   {storage_charge.mean():.4f} MW")
print(f"  平均总发电:     {total_gen.mean():.4f} MW")
print(f"  缺口/盈余:      {(load - total_gen).mean():.4f} MW")

if total_gen.mean() > load.mean():
    surplus_pct = (total_gen.mean() - load.mean()) / load.mean() * 100
    print(f"\n  [问题] 仍有盈余 {surplus_pct:.1f}%")
    print(f"  说明: 负荷提升和DER降低还不够！")

print("\n3. 配置验证:")
print("  当前配置 (来自最新config.yaml):")
print("    光伏: 0.20 MW")
print("    风电: 0.30 MW")
print("    储能: 0.40 MW")
print("    负荷: 38%")

# 检查是否配置生效
expected_load = 0.58 * 0.38  # 约0.220 MW
actual_load = load.mean()
print(f"\n  预期负荷: {expected_load:.4f} MW")
print(f"  实际负荷: {actual_load:.4f} MW")

if abs(actual_load - expected_load) > 0.01:
    print(f"  [警告] 负荷不匹配！配置可能未生效！")
    print(f"  差异: {abs(actual_load - expected_load):.4f} MW")
else:
    print(f"  [OK] 负荷配置已生效")

# 检查光伏容量
max_pv_actual = pv.max()
print(f"\n  预期光伏峰值: ~0.20 MW")
print(f"  实际光伏峰值: {max_pv_actual:.4f} MW")

if max_pv_actual > 0.21:
    print(f"  [警告] 光伏容量可能未更新！")

# 检查风电容量
max_wind_actual = wind.max()
print(f"\n  预期风电峰值: ~0.30 MW")
print(f"  实际风电峰值: {max_wind_actual:.4f} MW")

if max_wind_actual > 0.32:
    print(f"  [警告] 风电容量可能未更新！")

print("\n" + "=" * 80)
print("问题诊断")
print("=" * 80)

# 逐时段分析
print("\n逐时段能量平衡 (显示前6个时段):")
print("时段 | 负荷   | 光伏   | 风电   | 储能放 | 总发电 | 缺口   | 购电   | 售电")
print("-" * 80)
for i in range(6):
    deficit = load[i] - total_gen[i]
    print(f"{i:2d}   | {load[i]:.4f} | {pv[i]:.4f} | {wind[i]:.4f} | "
          f"{storage_discharge[i]:.4f} | {total_gen[i]:.4f} | {deficit:+.4f} | "
          f"{p_buy[i]:.4f} | {p_sell[i]:.4f}")

print("\n关键发现:")
if total_gen.mean() > load.mean():
    print(f"  1. DER发电({total_gen.mean():.4f}) > 负荷({load.mean():.4f})")
    print(f"  2. 盈余比例: {(total_gen.mean() - load.mean()) / load.mean() * 100:.1f}%")
    print(f"  3. 导致全天净售电")
    
    # 检查是否是缓存模型问题
    print("\n可能原因:")
    print("  A. 配置未生效（需要删除缓存的SAC模型）")
    print("  B. 储能策略过于激进（放电过多）")
    print("  C. 需要进一步调整参数")

print("\n" + "=" * 80)
print("建议方案")
print("=" * 80)

if actual_load < expected_load * 0.95:
    print("""
[关键] 负荷配置未生效！

解决方案:
1. 删除缓存的SAC模型:
   del models/sac_leader_real_trained.pt
   del models/sac_leader_real.pt
   
2. 重新训练:
   python train_complete_system.py
   
原因: SAC模型缓存了旧的Follower行为，需要重新学习
""")
else:
    print("""
负荷配置已生效，但仍有盈余。

进一步调整方案:
1. 再次提升B网负荷 (38% -> 42%)
2. 或再次降低B网DER (再降15%)
3. 或限制储能放电深度
""")

print("=" * 80)


