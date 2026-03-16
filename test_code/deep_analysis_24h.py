"""
深度分析24小时调度数据
从保存的game_input_predictions.json反推实际调度行为
"""
import json
import numpy as np
import sys
sys.path.append('.')

# 读取预测数据
with open('visualization_results/game/game_input_predictions.json', 'r') as f:
    pred_data = json.load(f)

with open('visualization_results/game/hourly_electricity_prices.json', 'r', encoding='utf-8') as f:
    price_data = json.load(f)

from game_layer.follower_optimizer import FollowerBOptimizer, FollowerCOptimizer
from game_layer.stackelberg_game import StackelbergGame

# 创建博弈游戏
game = StackelbergGame()
game.enable_sac_leader()

# 加载已训练的SAC模型（如果有）
try:
    game.leader.load('models/sac_leader_real_trained.pt')
    print("[OK] 加载SAC模型")
except:
    print("[WARN] 未加载SAC模型，使用默认定价")

print("\n" + "="*70)
print("24小时逐时调度详细分析")
print("="*70)

# 存储24小时数据
storage_b_24h = []
storage_c_24h = []
diesel_24h = []
pv_used_b = []
pv_used_c = []
wind_used_b = []
buy_b_24h = []
buy_c_24h = []
sell_b_24h = []
sell_c_24h = []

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
    
    # 求解博弈
    result = game.solve_one_round(
        load_pred=load_pred,
        pv_pred=pv_pred,
        wind_pred=wind_pred
    )
    
    fb = result['follower_b']
    fc = result['follower_c']
    
    storage_b_24h.append(fb.get('P_storage', 0))
    storage_c_24h.append(fc.get('P_storage', 0))
    diesel_24h.append(fb.get('P_diesel', 0))
    pv_used_b.append(fb.get('P_pv', 0))
    pv_used_c.append(fc.get('P_pv', 0))
    wind_used_b.append(fb.get('P_wind', 0))
    buy_b_24h.append(fb.get('P_buy', 0))
    buy_c_24h.append(fc.get('P_buy', 0))
    sell_b_24h.append(fb.get('P_sell', 0))
    sell_c_24h.append(fc.get('P_sell', 0))

# 转为numpy数组
storage_b = np.array(storage_b_24h)
storage_c = np.array(storage_c_24h)
storage_total = storage_b + storage_c

print(f"\n【储能调度分析】")
print(f"网络B储能（0.8MW容量）:")
print(f"  平均: {storage_b.mean():.4f} MW")
print(f"  最大充电: {storage_b.max():.4f} MW (第{storage_b.argmax()}时)")
print(f"  最大放电: {storage_b.min():.4f} MW (第{storage_b.argmin()}时)")
print(f"  充电时段数: {(storage_b > 0.01).sum()} / 24")
print(f"  放电时段数: {(storage_b < -0.01).sum()} / 24")

print(f"\n网络C储能（0.4MW容量）:")
print(f"  平均: {storage_c.mean():.4f} MW")
print(f"  最大充电: {storage_c.max():.4f} MW (第{storage_c.argmax()}时)")
print(f"  最大放电: {storage_c.min():.4f} MW (第{storage_c.argmin()}时)")
print(f"  充电时段数: {(storage_c > 0.01).sum()} / 24")
print(f"  放电时段数: {(storage_c < -0.01).sum()} / 24")

print(f"\n总储能:")
print(f"  平均: {storage_total.mean():.4f} MW")
print(f"  日充电量: {np.sum(storage_total[storage_total > 0]):.2f} MWh")
print(f"  日放电量: {-np.sum(storage_total[storage_total < 0]):.2f} MWh")
print(f"  循环次数: {min((storage_total > 0.01).sum(), (storage_total < -0.01).sum())}")

# 分析峰谷套利情况
prices = np.array(price_data['network_A_wholesale_price']['hourly_prices'])
print(f"\n【峰谷套利分析】")
print(f"电价峰值时段（前5小时）:")
peak_hours = np.argsort(prices)[-5:]
for h in peak_hours:
    status = "充电" if storage_total[h] > 0.01 else ("放电" if storage_total[h] < -0.01 else "待机")
    print(f"  {h}时: 电价{prices[h]:.4f}元/kWh, 储能{storage_total[h]:+.3f}MW ({status})")

print(f"\n电价谷值时段（前5小时）:")
valley_hours = np.argsort(prices)[:5]
for h in valley_hours:
    status = "充电" if storage_total[h] > 0.01 else ("放电" if storage_total[h] < -0.01 else "待机")
    print(f"  {h}时: 电价{prices[h]:.4f}元/kWh, 储能{storage_total[h]:+.3f}MW ({status})")

# 可再生能源利用率
pv_available = np.array(pred_data['pv']['median'])
wind_available = np.array(pred_data['wind']['median'])
pv_used = np.array(pv_used_b) + np.array(pv_used_c)
wind_used = np.array(wind_used_b)

print(f"\n【可再生能源利用率】")
pv_util = (pv_used[pv_available > 0].sum() / pv_available[pv_available > 0].sum() * 100)
wind_util = wind_used.sum() / wind_available.sum() * 100
print(f"光伏利用率: {pv_util:.1f}% ({pv_used.sum():.2f}/{pv_available.sum():.2f} MW)")
print(f"风电利用率: {wind_util:.1f}% ({wind_used.sum():.2f}/{wind_available.sum():.2f} MW)")

# 燃气发电
diesel_total = np.array(diesel_24h)
print(f"\n【燃气/柴油发电】")
print(f"总发电量: {diesel_total.sum():.3f} MWh")
print(f"使用时段数: {(diesel_total > 0.001).sum()} / 24")
if (diesel_total > 0.001).any():
    print(f"峰值: {diesel_total.max():.3f} MW (第{diesel_total.argmax()}时)")

# 购售电统计
print(f"\n【购售电行为】")
print(f"网络B: 购电{np.sum(buy_b_24h):.2f}MWh, 售电{np.sum(sell_b_24h):.2f}MWh, 净购电{np.sum(buy_b_24h) - np.sum(sell_b_24h):.2f}MWh")
print(f"网络C: 购电{np.sum(buy_c_24h):.2f}MWh, 售电{np.sum(sell_c_24h):.2f}MWh, 净购电{np.sum(buy_c_24h) - np.sum(sell_c_24h):.2f}MWh")

print("\n" + "="*70)
print("总结：")
if (storage_total > 0.01).sum() > 5 and (storage_total < -0.01).sum() > 5:
    print("[OK] 储能有充放电循环")
else:
    print("[X] 储能缺少充放电循环（单时段优化局限）")
    
if pv_util > 85:
    print("[OK] 光伏利用率良好")
elif pv_util > 60:
    print("[WARN] 光伏利用率一般")
else:
    print("[X] 光伏利用率偏低（负荷小或储能不足）")
    
if wind_util > 85:
    print("[OK] 风电利用率良好")
else:
    print("[WARN] 风电利用率有待提升")
print("="*70)

