"""
快速验证三网数据分配逻辑
"""
import numpy as np

# 模拟24小时数据
total_load = np.ones(24) * 0.58  # 总负荷0.58 MW
pv_total = np.array([0, 0, 0, 0, 0, 0, 0.3, 0.5, 0.7, 0.8, 0.8, 0.77, 0.7, 0.5, 0.3, 0.1, 0, 0, 0, 0, 0, 0, 0, 0])  # 光伏曲线
wind_total = np.ones(24) * 0.03  # 风电0.03 MW

# 三网负荷分配
load_a = total_load * 0.60  # A网60%
load_b = total_load * 0.25  # B网25%
load_c = total_load * 0.15  # C网15%

# DER容量配置
pv_capacity = {'A': 1.9, 'B': 0.4, 'C': 0.3}  # MW
wind_capacity = {'A': 1.0, 'B': 0.6}  # MW
storage_capacity = {'A': 1.5, 'B': 0.8, 'C': 0.4}  # MW

# A网光伏/风电分配（按容量比例）
total_pv_capacity = sum(pv_capacity.values())  # 2.6 MW
total_wind_capacity = sum(wind_capacity.values())  # 1.6 MW

pv_a = pv_total * (pv_capacity['A'] / total_pv_capacity)
wind_a = wind_total * (wind_capacity['A'] / total_wind_capacity)

print("="*60)
print("三网数据分配验证")
print("="*60)

print(f"\n总负荷: {total_load.mean():.3f} MW")
print(f"  A网(60%): {load_a.mean():.3f} MW")
print(f"  B网(25%): {load_b.mean():.3f} MW")
print(f"  C网(15%): {load_c.mean():.3f} MW")
print(f"  合计: {(load_a + load_b + load_c).mean():.3f} MW")
print(f"  验证: {np.allclose(total_load, load_a + load_b + load_c)}")

print(f"\n总光伏: {pv_total.mean():.3f} MW (峰值 {pv_total.max():.3f} MW)")
print(f"  A网容量占比: {pv_capacity['A']}/{total_pv_capacity} = {pv_capacity['A']/total_pv_capacity*100:.1f}%")
print(f"  A网光伏: {pv_a.mean():.3f} MW (峰值 {pv_a.max():.3f} MW)")

print(f"\n总风电: {wind_total.mean():.3f} MW")
print(f"  A网容量占比: {wind_capacity['A']}/{total_wind_capacity} = {wind_capacity['A']/total_wind_capacity*100:.1f}%")
print(f"  A网风电: {wind_a.mean():.3f} MW")

print(f"\n储能容量:")
print(f"  A网: {storage_capacity['A']} MW")
print(f"  B网: {storage_capacity['B']} MW")
print(f"  C网: {storage_capacity['C']} MW")

# 模拟A网能量平衡
print(f"\n【A网能量平衡测试】")
# 假设B/C没有交易（简化）
a_generation = pv_a + wind_a
power_deficit = load_a - a_generation

print(f"  负荷: {load_a.mean():.3f} MW")
print(f"  光伏+风电: {a_generation.mean():.3f} MW")
print(f"  缺口: {power_deficit.mean():.3f} MW")
print(f"  白天(10h): {power_deficit[10]:.3f} MW (应为负，盈余)")
print(f"  夜间(20h): {power_deficit[20]:.3f} MW (应为正，缺电)")

# 储能调节测试
storage_a = np.zeros(24)
grid_purchase_a = np.zeros(24)

for i in range(24):
    deficit = power_deficit[i]
    if deficit > 0:  # 缺电
        discharge = min(deficit, storage_capacity['A'])
        storage_a[i] = -discharge  # 放电为负
        grid_purchase_a[i] = deficit - discharge
    else:  # 盈余
        charge = min(-deficit, storage_capacity['A'])
        storage_a[i] = charge  # 充电为正
        grid_purchase_a[i] = -((-deficit) - charge)  # 剩余售电

print(f"\n  储能平均: {storage_a.mean():.4f} MW (应接近0)")
print(f"  储能充电时段: {(storage_a > 0.01).sum()}/24")
print(f"  储能放电时段: {(storage_a < -0.01).sum()}/24")
print(f"  购电平均: {grid_purchase_a.mean():.3f} MW")

# 能量平衡验证
balance = (pv_a + wind_a - storage_a + grid_purchase_a) - load_a
print(f"\n  能量平衡误差: {np.abs(balance).max():.6f} MW (应<0.001)")
print(f"  验证通过: {np.allclose(balance, 0, atol=1e-3)}")

print("="*60)

