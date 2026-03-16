import json

# 读取game_summary数据
with open('visualization_results/game/game_summary.json', encoding='utf-8') as f:
    data = json.load(f)

if "network_c" in data:
    c_data = data["network_c"]
    print("C网数据分析:")
    if "hourly_dispatch" in c_data:
        hourly = c_data["hourly_dispatch"]
        buy_sum = sum(h.get("P_buy", 0) for h in hourly)
        sell_sum = sum(h.get("P_sell", 0) for h in hourly)
        print(f"  24小时购电总和: {buy_sum:.6f} MW")
        print(f"  24小时售电总和: {sell_sum:.6f} MW")
        sell_hours = [h["hour"] for h in hourly if h.get("P_sell", 0) > 0.0001]
        buy_hours = [h["hour"] for h in hourly if h.get("P_buy", 0) > 0.0001]
        print(f"  售电时段: {sell_hours}")
        print(f"  购电时段: {buy_hours}")
        
        # 详细查看前6小时
        print("\n前6小时详细数据:")
        print(f"{'时段':>4} {'购电':>10} {'售电':>10} {'净购':>10}")
        print("-" * 40)
        for h in hourly[:6]:
            hour = h["hour"]
            buy = h.get("P_buy", 0)
            sell = h.get("P_sell", 0)
            net = buy - sell
            print(f"{hour:4d} {buy:10.6f} {sell:10.6f} {net:10.6f}")
    else:
        print("  未找到hourly_dispatch数据")
else:
    print("未找到network_c数据")



