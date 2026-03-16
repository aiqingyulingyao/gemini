"""
验证三网差异化负荷曲线
"""
import numpy as np
import matplotlib.pyplot as plt

# 定义典型日负荷系数
coeff_commercial = np.array([
    0.50, 0.50, 0.50, 0.50, 0.55, 0.65,  # 0-5时
    0.75, 0.85, 0.95, 1.10, 1.15, 1.15,  # 6-11时
    1.10, 1.10, 1.05, 1.00, 0.95, 0.85,  # 12-17时
    0.70, 0.60, 0.55, 0.50, 0.50, 0.50   # 18-23时
])

coeff_residential = np.array([
    0.40, 0.40, 0.40, 0.40, 0.50, 0.70,  # 0-5时
    1.00, 1.20, 1.10, 0.85, 0.75, 0.80,  # 6-11时
    0.85, 0.80, 0.75, 0.80, 0.90, 1.00,  # 12-17时
    1.20, 1.30, 1.25, 1.10, 0.80, 0.60   # 18-23时
])

coeff_ev = np.array([
    0.30, 0.30, 0.30, 0.30, 0.40, 0.50,  # 0-5时
    0.60, 0.70, 0.60, 0.50, 0.50, 0.50,  # 6-11时
    0.50, 0.50, 0.50, 0.60, 0.80, 1.00,  # 12-17时
    1.30, 1.50, 1.40, 1.20, 0.80, 0.50   # 18-23时
])

# 归一化
coeff_commercial = coeff_commercial / coeff_commercial.mean()
coeff_residential = coeff_residential / coeff_residential.mean()
coeff_ev = coeff_ev / coeff_ev.mean()

# 模拟总负荷（典型日）
total_load = np.array([0.40, 0.40, 0.40, 0.40, 0.45, 0.50,
                       0.55, 0.60, 0.62, 0.63, 0.65, 0.67,
                       0.68, 0.68, 0.66, 0.64, 0.62, 0.60,
                       0.63, 0.68, 0.70, 0.68, 0.60, 0.50])

# 三网负荷构造
load_a = np.zeros(24)
load_b = np.zeros(24)
load_c = np.zeros(24)

for i in range(24):
    # A网：70%工商业 + 30%居民
    coeff_a = 0.70 * coeff_commercial[i] + 0.30 * coeff_residential[i]
    load_a_raw = total_load[i] * 0.60 * coeff_a
    
    # B网：40%工商业 + 60%居民
    coeff_b = 0.40 * coeff_commercial[i] + 0.60 * coeff_residential[i]
    load_b_raw = total_load[i] * 0.25 * coeff_b
    
    # C网：30%居民 + 70%EV
    coeff_c = 0.30 * coeff_residential[i] + 0.70 * coeff_ev[i]
    load_c_raw = total_load[i] * 0.15 * coeff_c
    
    # 归一化
    total_raw = load_a_raw + load_b_raw + load_c_raw
    scale_factor = total_load[i] / total_raw
    
    load_a[i] = load_a_raw * scale_factor
    load_b[i] = load_b_raw * scale_factor
    load_c[i] = load_c_raw * scale_factor

# 验证能量守恒
print("="*60)
print("三网差异化负荷曲线验证")
print("="*60)

print(f"\n能量守恒验证:")
for i in range(24):
    total_check = load_a[i] + load_b[i] + load_c[i]
    error = abs(total_check - total_load[i])
    if error > 1e-6:
        print(f"  {i}时：误差={error:.9f} MW [FAILED]")

max_error = np.max(np.abs(load_a + load_b + load_c - total_load))
print(f"  最大误差: {max_error:.9f} MW")
print(f"  验证结果: {'PASS' if max_error < 1e-6 else 'FAILED'}")

print(f"\n三网负荷特征:")
print(f"  A网：平均{load_a.mean():.3f}MW, 峰值{load_a.max():.3f}MW@{load_a.argmax()}时")
print(f"       特征：白天峰值（工商业主导）")
print(f"  B网：平均{load_b.mean():.3f}MW, 峰值{load_b.max():.3f}MW@{load_b.argmax()}时")
print(f"       特征：早晚双峰（居民主导）")
print(f"  C网：平均{load_c.mean():.3f}MW, 峰值{load_c.max():.3f}MW@{load_c.argmax()}时")
print(f"       特征：晚高峰（EV充电主导）")

print(f"\n峰值时刻分析:")
print(f"  A网峰值: {load_a.argmax()}时 - {'白天工作时段' if 9<=load_a.argmax()<=17 else '其他'}")
print(f"  B网峰值: {load_b.argmax()}时 - {'早晚高峰' if load_b.argmax() in [7,8,18,19,20] else '其他'}")
print(f"  C网峰值: {load_c.argmax()}时 - {'晚高峰EV充电' if 18<=load_c.argmax()<=22 else '其他'}")

# 绘图对比
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

# 子图1：三网负荷曲线对比
hours = np.arange(24)
ax1.plot(hours, load_a, 'b-o', linewidth=2, markersize=4, label='A网（70%工商业+30%居民）')
ax1.plot(hours, load_b, 'r-s', linewidth=2, markersize=4, label='B网（40%工商业+60%居民）')
ax1.plot(hours, load_c, 'g-^', linewidth=2, markersize=4, label='C网（30%居民+70%EV）')
ax1.axvline(x=load_a.argmax(), color='b', linestyle='--', alpha=0.3, label=f'A峰值@{load_a.argmax()}时')
ax1.axvline(x=load_b.argmax(), color='r', linestyle='--', alpha=0.3, label=f'B峰值@{load_b.argmax()}时')
ax1.axvline(x=load_c.argmax(), color='g', linestyle='--', alpha=0.3, label=f'C峰值@{load_c.argmax()}时')

ax1.set_xlabel('时间 (h)', fontsize=12)
ax1.set_ylabel('负荷 (MW)', fontsize=12)
ax1.set_title('三网差异化负荷曲线对比', fontsize=14, fontweight='bold')
ax1.legend(loc='best', fontsize=10)
ax1.grid(True, alpha=0.3)
ax1.set_xlim([0, 23])

# 子图2：能量守恒验证
balance_error = (load_a + load_b + load_c) - total_load
ax2.plot(hours, balance_error * 1e6, 'r-o', linewidth=2, markersize=5)
ax2.axhline(y=0, color='k', linestyle='--', linewidth=1)
ax2.fill_between(hours, -1, 1, alpha=0.2, color='green', label='容许范围±1μW')

ax2.set_xlabel('时间 (h)', fontsize=12)
ax2.set_ylabel('能量平衡误差 (μW)', fontsize=12)
ax2.set_title('能量守恒验证（load_a + load_b + load_c - total_load）', fontsize=14, fontweight='bold')
ax2.legend(loc='best', fontsize=10)
ax2.grid(True, alpha=0.3)
ax2.set_xlim([0, 23])
ax2.set_ylim([-2, 2])

plt.tight_layout()
plt.savefig('test_code/three_network_load_verification.png', dpi=300, bbox_inches='tight')
print(f"\n[OK] 验证图已保存: test_code/three_network_load_verification.png")

print("="*60)

