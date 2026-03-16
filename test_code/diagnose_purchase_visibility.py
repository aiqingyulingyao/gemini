"""诊断购电不可见问题"""
import json
import numpy as np

# 尝试读取可能的数据文件
try:
    with open('visualization_results/game/game_input_predictions.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print("="*70)
    print("game_input_predictions.json 内容分析")
    print("="*70)
    
    # 查看结构
    for key in data.keys():
        if isinstance(data[key], dict):
            print(f"\n[{key}] 包含键: {list(data[key].keys())}")
            if 'median' in data[key]:
                values = data[key]['median']
                if isinstance(values, list):
                    arr = np.array(values)
                    print(f"  median: 长度={len(values)}, 均值={arr.mean():.4f}, 最大={arr.max():.4f}, 最小={arr.min():.4f}")
        else:
            print(f"\n[{key}]: {type(data[key])}")
    
except Exception as e:
    print(f"无法读取game_input_predictions.json: {e}")

print("\n" + "="*70)
print("检查可能的模型输出文件")
print("="*70)

import os
vis_dir = 'visualization_results/game'
files = os.listdir(vis_dir)
print(f"\n可用文件:")
for f in files:
    file_path = os.path.join(vis_dir, f)
    if os.path.isfile(file_path):
        size = os.path.getsize(file_path)
        print(f"  - {f} ({size} bytes)")

# 尝试读取hourly_electricity_prices.json
try:
    with open('visualization_results/game/hourly_electricity_prices.json', 'r', encoding='utf-8') as f:
        prices = json.load(f)
    
    print("\n" + "="*70)
    print("hourly_electricity_prices.json 分析")
    print("="*70)
    
    if isinstance(prices, dict):
        for hour, price in prices.items():
            print(f"  {hour}时: {price:.6f} 元/kWh")
    
except Exception as e:
    print(f"\n无法读取hourly_electricity_prices.json: {e}")

print("\n" + "="*70)
print("结论：需要重新运行train_complete_system.py生成完整数据")
print("="*70)

