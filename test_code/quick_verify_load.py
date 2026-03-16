"""快速验证三网负荷曲线差异化"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 典型负荷系数
coeff_commercial = np.array([
    0.50, 0.50, 0.50, 0.50, 0.55, 0.65,
    0.75, 0.85, 0.95, 1.10, 1.15, 1.15,
    1.10, 1.10, 1.05, 1.00, 0.95, 0.85,
    0.70, 0.60, 0.55, 0.50, 0.50, 0.50
])

coeff_residential = np.array([
    0.40, 0.40, 0.40, 0.40, 0.50, 0.70,
    1.00, 1.20, 1.10, 0.85, 0.75, 0.80,
    0.85, 0.80, 0.75, 0.80, 0.90, 1.00,
    1.20, 1.30, 1.25, 1.10, 0.80, 0.60
])

coeff_ev = np.array([
    0.30, 0.30, 0.30, 0.30, 0.40, 0.50,
    0.60, 0.70, 0.60, 0.50, 0.50, 0.50,
    0.50, 0.50, 0.50, 0.60, 0.80, 1.00,
    1.30, 1.50, 1.40, 1.20, 0.80, 0.50
])

# 归一化
coeff_commercial = coeff_commercial / coeff_commercial.mean()
coeff_residential = coeff_residential / coeff_residential.mean()
coeff_ev = coeff_ev / coeff_ev.mean()

# 模拟总负荷
total_load = np.array([0.40, 0.40, 0.40, 0.40, 0.45, 0.50,
                       0.55, 0.60, 0.62, 0.63, 0.65, 0.67,
                       0.68, 0.68, 0.66, 0.64, 0.62, 0.60,
                       0.63, 0.68, 0.70, 0.68, 0.60, 0.50])

load_a, load_b, load_c = np.zeros(24), np.zeros(24), np.zeros(24)

for i in range(24):
    coeff_a = 0.70 * coeff_commercial[i] + 0.30 * coeff_residential[i]
    load_a_raw = total_load[i] * 0.60 * coeff_a
    
    coeff_b = 0.40 * coeff_commercial[i] + 0.60 * coeff_residential[i]
    load_b_raw = total_load[i] * 0.25 * coeff_b
    
    coeff_c = 0.30 * coeff_residential[i] + 0.70 * coeff_ev[i]
    load_c_raw = total_load[i] * 0.15 * coeff_c
    
    total_raw = load_a_raw + load_b_raw + load_c_raw
    scale_factor = total_load[i] / total_raw
    
    load_a[i] = load_a_raw * scale_factor
    load_b[i] = load_b_raw * scale_factor
    load_c[i] = load_c_raw * scale_factor

# 验证
print("="*60)
print("三网差异化负荷曲线验证")
print("="*60)
print(f"\nA网（70%工商业+30%居民）：峰值{load_a.max():.3f}MW @ {load_a.argmax()}时")
print(f"B网（40%工商业+60%居民）：峰值{load_b.max():.3f}MW @ {load_b.argmax()}时")
print(f"C网（30%居民+70%EV）：峰值{load_c.max():.3f}MW @ {load_c.argmax()}时")
print(f"\n能量守恒误差: {np.max(np.abs(load_a + load_b + load_c - total_load)):.9f} MW")
print("="*60)

# 绘图
fig, ax = plt.subplots(figsize=(14, 6))
hours = np.arange(24)

ax.plot(hours, load_a, 'b-o', linewidth=2.5, markersize=6, label='A网（工商业主导→白天峰值）')
ax.plot(hours, load_b, 'r-s', linewidth=2.5, markersize=6, label='B网（居民主导→早晚双峰）')
ax.plot(hours, load_c, 'g-^', linewidth=2.5, markersize=6, label='C网（EV主导→晚高峰）')

# 标注峰值
ax.axvline(x=load_a.argmax(), color='b', linestyle='--', alpha=0.3, linewidth=2)
ax.axvline(x=load_b.argmax(), color='r', linestyle='--', alpha=0.3, linewidth=2)
ax.axvline(x=load_c.argmax(), color='g', linestyle='--', alpha=0.3, linewidth=2)

ax.text(load_a.argmax(), load_a.max()*1.05, f'{load_a.argmax()}时', ha='center', color='blue', fontsize=10, fontweight='bold')
ax.text(load_b.argmax(), load_b.max()*1.05, f'{load_b.argmax()}时', ha='center', color='red', fontsize=10, fontweight='bold')
ax.text(load_c.argmax(), load_c.max()*1.05, f'{load_c.argmax()}时', ha='center', color='green', fontsize=10, fontweight='bold')

ax.set_xlabel('时间 (h)', fontsize=13, fontweight='bold')
ax.set_ylabel('负荷 (MW)', fontsize=13, fontweight='bold')
ax.set_title('三网差异化负荷曲线对比（基于电力系统理论）', fontsize=15, fontweight='bold', pad=15)
ax.legend(loc='upper left', fontsize=11, frameon=True, shadow=True)
ax.grid(True, alpha=0.3, linestyle='--')
ax.set_xlim([-0.5, 23.5])
ax.set_xticks(range(0, 24, 2))

plt.tight_layout()
plt.savefig('test_code/load_differentiation_preview.png', dpi=300, bbox_inches='tight')
print(f"\n[OK] 预览图已保存: test_code/load_differentiation_preview.png")

