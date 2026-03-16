"""
检查风电数据
"""
import json
import numpy as np

with open('visualization_results/game/game_input_predictions.json', 'r', encoding='utf-8') as f:
    pred = json.load(f)

wind_data = np.array(pred['wind']['median'])
pv_data = np.array(pred['pv']['median'])
load_data = np.array(pred['load']['median'])

print("="*60)
print("各能源数据对比分析")
print("="*60)

print(f"\n负荷:")
print(f"  平均: {load_data.mean():.3f} MW")
print(f"  范围: [{load_data.min():.3f}, {load_data.max():.3f}] MW")

print(f"\n光伏:")
print(f"  平均: {pv_data.mean():.3f} MW")
print(f"  峰值: {pv_data.max():.3f} MW")
print(f"  占负荷比: {pv_data.mean() / load_data.mean() * 100:.1f}%")

print(f"\n风电:")
print(f"  平均: {wind_data.mean():.3f} MW")
print(f"  范围: [{wind_data.min():.3f}, {wind_data.max():.3f}] MW")
print(f"  占负荷比: {wind_data.mean() / load_data.mean() * 100:.1f}%")
print(f"  占光伏比: {wind_data.mean() / pv_data.mean() * 100:.1f}%")

print(f"\n可视化问题分析:")
if wind_data.mean() < 0.05:
    print(f"  [!] 风电平均功率{wind_data.mean():.3f}MW < 0.05MW")
    print(f"  [!] 相对负荷{load_data.mean():.3f}MW，只有{wind_data.mean() / load_data.mean() * 100:.1f}%")
    print(f"  [!] 在堆叠图上几乎看不见（柱子太细）")
    
print(f"\n24小时风电详细数据:")
print("时刻 | 风电(MW) | 占负荷比")
print("-"*40)
for h in range(24):
    print(f"{h:2d}h  | {wind_data[h]:.4f}  | {wind_data[h]/load_data[h]*100:5.1f}%")

print("="*60)

