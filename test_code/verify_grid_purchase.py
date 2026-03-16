"""
快速验证购电数据
"""
import json
import numpy as np
import sys
sys.path.append('.')

# 读取24小时博弈结果（从已保存的预测数据反推）
with open('visualization_results/game/game_input_predictions.json', 'r') as f:
    pred_data = json.load(f)

from game_layer.stackelberg_game import StackelbergGame

game = StackelbergGame()
game.enable_sac_leader()

try:
    game.leader.load('models/sac_leader_real_trained.pt')
except:
    pass

# 收集24小时数据
buy_b_list = []
sell_b_list = []
buy_c_list = []
sell_c_list = []
net_purchase_list = []

for hour in range(24):
    load_pred = (pred_data['load']['lower'][hour],
                 pred_data['load']['median'][hour],
                 pred_data['load']['upper'][hour])
    pv_pred = (pred_data['pv']['lower'][hour],
               pred_data['pv']['median'][hour],
               pred_data['pv']['upper'][hour])
    wind_pred = (pred_data['wind']['lower'][hour],
                 pred_data['wind']['median'][hour],
                 pred_data['wind']['upper'][hour])
    
    result = game.solve_one_round(
        load_pred=load_pred,
        pv_pred=pv_pred,
        wind_pred=wind_pred
    )
    
    fb = result['follower_b']
    fc = result['follower_c']
    
    buy_b = fb.get('P_buy', 0)
    sell_b = fb.get('P_sell', 0)
    buy_c = fc.get('P_buy', 0)
    sell_c = fc.get('P_sell', 0)
    
    net_purchase = (buy_b - sell_b) + (buy_c - sell_c)
    
    buy_b_list.append(buy_b)
    sell_b_list.append(sell_b)
    buy_c_list.append(buy_c)
    sell_c_list.append(sell_c)
    net_purchase_list.append(net_purchase)

buy_b_arr = np.array(buy_b_list)
sell_b_arr = np.array(sell_b_list)
buy_c_arr = np.array(buy_c_list)
sell_c_arr = np.array(sell_c_list)
net_purchase_arr = np.array(net_purchase_list)

print("="*60)
print("购电数据详细分析")
print("="*60)

print(f"\n网络B:")
print(f"  购电: 总计{np.sum(buy_b_arr):.2f}MWh, 平均{np.mean(buy_b_arr):.3f}MW")
print(f"  售电: 总计{np.sum(sell_b_arr):.2f}MWh, 平均{np.mean(sell_b_arr):.3f}MW")
print(f"  净购电: {np.sum(buy_b_arr) - np.sum(sell_b_arr):.2f}MWh")

print(f"\n网络C:")
print(f"  购电: 总计{np.sum(buy_c_arr):.2f}MWh, 平均{np.mean(buy_c_arr):.3f}MW")
print(f"  售电: 总计{np.sum(sell_c_arr):.2f}MWh, 平均{np.mean(sell_c_arr):.3f}MW")
print(f"  净购电: {np.sum(buy_c_arr) - np.sum(sell_c_arr):.2f}MWh")

print(f"\n总净购电:")
print(f"  24小时总计: {np.sum(net_purchase_arr):.2f}MWh")
print(f"  平均功率: {np.mean(net_purchase_arr):.3f}MW")
print(f"  正值时段数(实际购电): {(net_purchase_arr > 0.001).sum()}/24")
print(f"  负值时段数(实际售电): {(net_purchase_arr < -0.001).sum()}/24")

# 检查堆叠图中的购电数据
grid_purchase = np.maximum(net_purchase_arr, 0)
print(f"\n堆叠图中的购电数据:")
print(f"  经过np.maximum(0)处理后: 总计{np.sum(grid_purchase):.2f}MWh, 平均{np.mean(grid_purchase):.3f}MW")
print(f"  非零时段数: {(grid_purchase > 0.001).sum()}/24")

if np.sum(grid_purchase) < 0.1:
    print(f"\n[!] 警告: 购电数据几乎为0，堆叠图上看不到紫色是正常的！")
    print(f"[!] 原因: B和C网都在售电，净购电为负")
else:
    print(f"\n[OK] 购电数据正常，应该能在堆叠图上看到")

print("\n逐时详细数据（仅显示前8小时）:")
print("时刻 | 购电B  | 售电B  | 购电C  | 售电C  | 净购电  | 堆叠图值")
print("-"*70)
for h in range(8):
    print(f"{h:2d}h | {buy_b_list[h]:.3f} | {sell_b_list[h]:.3f} | {buy_c_list[h]:.3f} | {sell_c_list[h]:.3f} | {net_purchase_list[h]:+.3f} | {grid_purchase[h]:.3f}")

print("="*60)

