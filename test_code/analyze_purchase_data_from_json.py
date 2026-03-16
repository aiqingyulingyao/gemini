"""分析保存的详细数据，诊断购电可见性问题"""
import json
import numpy as np

print("=" * 80)
print("分析B网详细数据 - 诊断购电可见性")
print("=" * 80)

try:
    with open('visualization_results/game/detailed_b_network_data.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    network_b = data['network_b']
    
    print(f"\n找到 {len(network_b)} 小时的数据\n")
    
    # 提取数据
    hours = [item['hour'] for item in network_b]
    p_buy = np.array([item['P_buy'] for item in network_b])
    p_sell = np.array([item['P_sell'] for item in network_b])
    net_purchase = p_buy - p_sell
    pv = np.array([item['pv'] for item in network_b])
    wind = np.array([item['wind'] for item in network_b])
    storage = np.array([item['storage'] for item in network_b])
    diesel = np.array([item['diesel'] for item in network_b])
    load = np.array([item['load'] for item in network_b])
    
    # 显示前6小时详细数据
    print("前6小时详细数据:")
    print("-" * 80)
    print(f"{'时段':>4} {'购电':>8} {'售电':>8} {'净购':>8} {'光伏':>8} {'风电':>8} {'储能':>8} {'负荷':>8}")
    print("-" * 80)
    for i in range(min(6, len(network_b))):
        print(f"{hours[i]:4d} {p_buy[i]:8.4f} {p_sell[i]:8.4f} {net_purchase[i]:8.4f} "
              f"{pv[i]:8.4f} {wind[i]:8.4f} {storage[i]:8.4f} {load[i]:8.4f}")
    
    # 统计分析
    print("\n" + "=" * 80)
    print("24小时统计分析")
    print("=" * 80)
    
    print(f"\n购售电统计:")
    print(f"  平均购电: {p_buy.mean():.6f} MW")
    print(f"  最大购电: {p_buy.max():.6f} MW (时段 {p_buy.argmax()})")
    print(f"  最小购电: {p_buy.min():.6f} MW")
    print(f"  平均售电: {p_sell.mean():.6f} MW")
    print(f"  最大售电: {p_sell.max():.6f} MW (时段 {p_sell.argmax()})")
    
    print(f"\n净购电统计:")
    print(f"  平均净购: {net_purchase.mean():.6f} MW")
    print(f"  最大净购: {net_purchase.max():.6f} MW (时段 {net_purchase.argmax()})")
    print(f"  最小净购: {net_purchase.min():.6f} MW (时段 {net_purchase.argmin()})")
    print(f"  净购>0时段: {(net_purchase > 0).sum()}/24")
    print(f"  净售>0时段: {(net_purchase < 0).sum()}/24")
    print(f"  净购=0时段: {(net_purchase == 0).sum()}/24")
    
    print(f"\nDER出力统计:")
    print(f"  平均光伏: {pv.mean():.6f} MW")
    print(f"  平均风电: {wind.mean():.6f} MW")
    print(f"  平均储能: {storage.mean():.6f} MW (正=充电,负=放电)")
    print(f"  平均柴油: {diesel.mean():.6f} MW")
    print(f"  平均负荷: {load.mean():.6f} MW")
    
    # 能量平衡检查
    generation = pv + wind + diesel - storage + p_buy
    consumption = load + p_sell
    balance_error = generation - consumption
    
    print(f"\n能量平衡检查:")
    print(f"  平均发电: {generation.mean():.6f} MW")
    print(f"  平均负荷: {consumption.mean():.6f} MW")
    print(f"  平均误差: {balance_error.mean():.6f} MW")
    print(f"  最大误差: {np.abs(balance_error).max():.6f} MW")
    
    # 诊断结论
    print("\n" + "=" * 80)
    print("诊断结论")
    print("=" * 80)
    
    if p_buy.max() < 0.0001:
        print("\n[严重问题] 购电量几乎为0！")
        print("  原因: 经济参数修改未生效，或Follower仍选择售电策略")
        print("  建议:")
        print("    1. 删除models/下的SAC缓存文件")
        print("    2. 检查follower_optimizer.py中的参数是否正确")
        print("    3. 检查utils/config.yaml中的diesel_cost是否为0.8/1.0")
    
    elif net_purchase.mean() < -0.001:
        print(f"\n[问题] B网平均净售电 ({net_purchase.mean():.6f} MW)")
        print("  原因: Follower角色定位错误，作为'发电厂'而非'用电方'")
        print("  建议:")
        print("    1. 进一步提高diesel_cost (当前0.8/1.0 → 建议1.5/2.0)")
        print("    2. 降低renewable_incentive (当前0.03 → 建议0.01)")
        print("    3. 增加purchase_cost系数 (当前1.2 → 建议0.9，使购电更便宜)")
    
    elif net_purchase.mean() > 0 and net_purchase.mean() < 0.01:
        print(f"\n[可视化问题] B网净购电存在但很小 ({net_purchase.mean():.6f} MW)")
        print(f"  最大净购: {net_purchase.max():.6f} MW")
        print("  原因: DER出力已基本满足负荷，购电需求小")
        print("  可视化改进建议:")
        print("    1. 调整堆叠图Y轴范围，放大显示小功率")
        print("    2. 在购电条上添加数值标签")
        print("    3. 使用对数坐标或分离显示购售电")
    
    elif net_purchase.mean() > 0.01:
        print(f"\n[正常] B网净购电正常 ({net_purchase.mean():.6f} MW)")
        print(f"  最大净购: {net_purchase.max():.6f} MW")
        print("  如果图中仍不可见，检查:")
        print("    1. 堆叠图的绘图顺序（purchase应在顶层）")
        print("    2. 颜色对比度（紫色是否与背景区分）")
        print("    3. 插值算法是否平滑掉了小值")
    
    # 输出需要购电的典型时段
    if (net_purchase > 0).sum() > 0:
        print(f"\n需要购电的时段（净购>0）:")
        purchase_hours = np.where(net_purchase > 0)[0]
        for h in purchase_hours[:10]:  # 最多显示10个
            print(f"  时段{h}: 净购={net_purchase[h]:.4f} MW, "
                  f"DER总出力={(pv[h]+wind[h]+diesel[h]-storage[h]):.4f} MW, "
                  f"负荷={load[h]:.4f} MW")
    
    print("\n" + "=" * 80)
    
except FileNotFoundError:
    print("\n[错误] 未找到 detailed_b_network_data.json")
    print("请先运行 train_complete_system.py 生成数据文件")
except Exception as e:
    print(f"\n[错误] 读取数据失败: {e}")
    import traceback
    traceback.print_exc()

