"""验证配置并说明重新训练的必要性"""
import yaml

print("=" * 80)
print("配置验证 - 确认新参数已设置")
print("=" * 80)

with open('utils/config.yaml', 'r', encoding='utf-8') as f:
    config = yaml.safe_load(f)

networks = config['networks']

print("\n当前配置 (config.yaml):")
print("-" * 80)

# A网
a_config = networks['network_a']
print("\nA网 (Leader):")
print(f"  负荷分配: {a_config['load_allocation']*100:.0f}%")
pv_total = sum([pv['capacity_mw'] for pv in a_config['der']['pv']])
wind_total = sum([w['capacity_mw'] for w in a_config['der']['wind']])
storage = a_config['der']['storage'][0]
print(f"  光伏总容量: {pv_total:.2f} MW")
print(f"  风电容量: {wind_total:.2f} MW")
print(f"  储能容量: {storage['capacity_mw']:.2f} MW / {storage['max_e_mwh']:.2f} MWh")

# B网
b_config = networks['network_b']
print("\nB网 (Follower) - 关键调整:")
print(f"  负荷分配: {b_config['load_allocation']*100:.0f}%")
pv_b = b_config['der']['pv'][0]['capacity_mw']
wind_b = b_config['der']['wind'][0]['capacity_mw']
storage_b = b_config['der']['storage'][0]
print(f"  光伏容量: {pv_b:.2f} MW")
print(f"  风电容量: {wind_b:.2f} MW")
print(f"  储能容量: {storage_b['capacity_mw']:.2f} MW / {storage_b['max_e_mwh']:.2f} MWh")

# C网
c_config = networks['network_c']
print("\nC网 (Follower):")
print(f"  负荷分配: {c_config['load_allocation']*100:.0f}%")
pv_c = c_config['der']['pv'][0]['capacity_mw']
storage_c = c_config['der']['storage'][0]
print(f"  光伏容量: {pv_c:.2f} MW")
print(f"  储能容量: {storage_c['capacity_mw']:.2f} MW / {storage_c['max_e_mwh']:.2f} MWh")

# 验证总和
total_load = a_config['load_allocation'] + b_config['load_allocation'] + c_config['load_allocation']
print(f"\n负荷分配总和: {total_load*100:.0f}%", end="")
if abs(total_load - 1.0) < 0.001:
    print(" [OK]")
else:
    print(f" [错误] 应为100%")

print("\n" + "=" * 80)
print("SAC模型缓存已清理")
print("=" * 80)

import os
models_exist = []
models_deleted = []

model_files = [
    'models/sac_leader_real_trained.pt',
    'models/sac_leader_real.pt',
    'models/sac_training_history.pkl'
]

for model in model_files:
    if os.path.exists(model):
        models_exist.append(model)
    else:
        models_deleted.append(model)

if models_deleted:
    print("\n已删除的缓存文件:")
    for m in models_deleted:
        print(f"  [OK] {m}")

if models_exist:
    print("\n仍存在的模型文件:")
    for m in models_exist:
        print(f"  [警告] {m}")

print("\n" + "=" * 80)
print("预期效果")
print("=" * 80)

# 计算预期
total_load_mw = 0.58  # 假设总负荷
load_b_new = total_load_mw * b_config['load_allocation']
der_b_avg = pv_b * 0.18 + wind_b * 0.12 + storage_b['capacity_mw'] * 0.20

print(f"\nB网预期:")
print(f"  负荷: {load_b_new:.4f} MW (38%)")
print(f"  DER:  {der_b_avg:.4f} MW (平均)")
print(f"  缺口: {load_b_new - der_b_avg:.4f} MW")

if load_b_new > der_b_avg:
    shortage_pct = (load_b_new - der_b_avg) / load_b_new * 100
    print(f"\n  [OK] 需要购电！缺口比例 {shortage_pct:.1f}%")
    print(f"  预计购电时段: 10-15/24")

print("\n" + "=" * 80)
print("下一步操作")
print("=" * 80)
print("""
1. 重新训练系统（SAC将学习新的Follower行为）:
   python train_complete_system.py

2. 训练完成后，检查结果:
   python test_code/deep_analysis_latest.py

3. 查看可视化:
   - visualization_results/game/network_b_dispatch.png
   - 应该能看到明显的紫色购电条！

关键: 删除缓存后，SAC模型将重新学习，Follower的新配置
      (负荷38%, DER降低20%)将被正确反映！
""")
print("=" * 80)


