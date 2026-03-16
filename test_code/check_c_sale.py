import numpy as np
import json

# 尝试从训练输出日志或临时数据读取
# 由于没有保存C网的详细数据，我们需要从game_results重新提取

# 读取game_input数据看是否有线索
try:
    with open('visualization_results/game/game_input_predictions.json', encoding='utf-8') as f:
        input_data = json.load(f)
    print("找到game_input数据")
    print(f"数据键: {input_data.keys()}")
except:
    print("未找到game_input数据")

# 检查是否有其他C网相关的JSON文件
import os
game_dir = 'visualization_results/game'
json_files = [f for f in os.listdir(game_dir) if f.endswith('.json')]
print(f"\n可用的JSON文件: {json_files}")

# 读取detailed_b_network_data看结构
with open('visualization_results/game/detailed_b_network_data.json', encoding='utf-8') as f:
    b_data = json.load(f)
    print(f"\nB网数据结构: {b_data.keys()}")
    print(f"B网第一条记录: {b_data['network_b'][0]}")



