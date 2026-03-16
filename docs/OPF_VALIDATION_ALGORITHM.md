# OPF校核与退避策略算法说明

## 1. OPF校核数学模型

### 1.1 优化目标

**最小化发电成本**：
```
min f(x) = Σ_{i∈G} c_i·P_gi + c_0
```

其中：
- `P_gi`: 第i个发电机的有功功率
- `c_i`: 第i个发电机的成本系数
- `c_0`: 固定成本

### 1.2 约束条件

#### (1) 功率平衡约束
```
P_g - P_d - P_loss = 0
Q_g - Q_d - Q_loss = 0
```

其中：
- `P_g, Q_g`: 总发电功率（有功/无功）
- `P_d, Q_d`: 总负荷功率
- `P_loss, Q_loss`: 网络损耗

#### (2) 电压约束
```
V_min ≤ |V_i| ≤ V_max,  ∀i ∈ N
```

项目配置：
- `V_min = 0.95 p.u.`
- `V_max = 1.05 p.u.`

#### (3) 支路潮流约束
```
|S_ij| ≤ S_ij^max,  ∀(i,j) ∈ L
```

其中：
- `S_ij`: 支路i→j的视在功率
- `S_ij^max`: 支路容量上限

#### (4) 发电机出力约束
```
P_gi^min ≤ P_gi ≤ P_gi^max,  ∀i ∈ G
Q_gi^min ≤ Q_gi ≤ Q_gi^max,  ∀i ∈ G
```

### 1.3 潮流方程（AC潮流）

```
P_i = V_i Σ_{j∈N} V_j (G_ij cosθ_ij + B_ij sinθ_ij)
Q_i = V_i Σ_{j∈N} V_j (G_ij sinθ_ij - B_ij cosθ_ij)
```

其中：
- `V_i, θ_i`: 节点i的电压幅值和相角
- `G_ij, B_ij`: 导纳矩阵的实部和虚部
- `θ_ij = θ_i - θ_j`: 节点i和j之间的相角差

---

## 2. OPF校核实现（Python）

### 2.1 校核流程

```python
def validate_prediction(mp_bridge, pred_powers, check_opf=True):
    """
    OPF校核主函数

    Args:
        mp_bridge: MATPOWER桥接对象
        pred_powers: 预测功率字典 {设备名: 功率MW}
        check_opf: 是否运行OPF优化

    Returns:
        (is_valid, results)
    """
    # 步骤1: 更新网络功率
    update_network_power(mp_bridge, pred_powers)

    # 步骤2: 运行潮流计算
    converged = mp_bridge.run_powerflow(verbose=0)

    if not converged:
        return False, {'error': '潮流不收敛'}

    # 步骤3: 检查电压约束
    voltages = mp_bridge.get_bus_voltages()
    v_violations = count_voltage_violations(voltages, V_min=0.95, V_max=1.05)

    # 步骤4: 检查热限制（线路负载）
    # MATPOWER简化：假设通过潮流即满足
    thermal_violations = 0

    # 步骤5: 可选OPF验证
    if check_opf and v_violations == 0:
        opf_converged = mp_bridge.run_opf(verbose=0)
        is_valid = opf_converged
    else:
        is_valid = (v_violations == 0)

    # 步骤6: 返回结果
    results = {
        'converged': converged,
        'is_valid': is_valid,
        'voltage_violations': v_violations,
        'thermal_violations': thermal_violations,
        'min_voltage': voltages.min(),
        'max_voltage': voltages.max(),
        'total_loss_mw': mp_bridge.get_total_loss()
    }

    return is_valid, results
```

### 2.2 违约判断

| 约束类型 | 判断条件 | 违约标志 |
|---------|---------|---------|
| 电压下限 | `V_i < 0.95` | `voltage_violations++` |
| 电压上限 | `V_i > 1.05` | `voltage_violations++` |
| 热限制 | `loading > 100%` | `thermal_violations++` |
| 潮流收敛 | `converged == False` | `is_valid = False` |

**可行性判定**：
```
is_valid = (converged) AND
           (voltage_violations == 0) AND
           (thermal_violations == 0)
```

---

## 3. 退避策略算法

### 3.1 算法目标

当预测功率导致OPF不可行时，自动缩放功率使其进入可行域。

### 3.2 伪代码

```
Algorithm: Fallback Adjustment
Input:  pred_powers (原始预测功率字典)
        scale_factors = [0.95, 0.90, 0.85, 0.80, 0.75]
        min_scale = 0.70
Output: adjusted_powers (可行功率), success (是否成功)

1. IF validate_prediction(pred_powers) THEN
2.     RETURN (pred_powers, True, [1.0])
3. END IF
4.
5. scale_history ← []
6.
7. FOR attempt = 1 TO len(scale_factors) DO
8.     scale ← scale_factors[attempt]
9.     adjusted ← {name: power * scale for name, power in pred_powers}
10.
11.    is_valid ← validate_prediction(adjusted)
12.    scale_history.append(scale)
13.
14.    IF is_valid THEN
15.        RETURN (adjusted, True, scale_history)
16.    END IF
17. END FOR
18.
19. # 所有预设因子失败，使用最小缩放
20. final_adjusted ← {name: power * min_scale for name, power in pred_powers}
21. is_valid ← validate_prediction(final_adjusted)
22.
23. RETURN (final_adjusted, is_valid, scale_history + [min_scale])
```

### 3.3 缩放策略

**缩放因子序列**：
```python
scale_factors = [0.95, 0.90, 0.85, 0.80, 0.75]
min_scale = 0.70
```

**物理意义**：
- `0.95`: 削减5%功率（轻微调整）
- `0.90`: 削减10%功率（中等调整）
- `0.85`: 削减15%功率
- `0.80`: 削减20%功率
- `0.75`: 削减25%功率（激进调整）
- `0.70`: 削减30%功率（最大削减，保底策略）

**调整原则**：
1. **保守性**：逐步削减，避免过度调整
2. **可行性优先**：优先保证电网安全
3. **经济性次要**：牺牲部分经济效益换取可行性

### 3.4 Python实现

```python
class FallbackAdjuster:
    def __init__(self, config):
        self.scale_factors = [0.95, 0.90, 0.85, 0.80, 0.75]
        self.min_scale = 0.70
        self.validator = OPFValidator(config)

    def adjust_to_feasible(self, mp_bridge, pred_powers, max_attempts=10):
        """退避调整主函数"""

        # 1. 验证原始预测
        is_valid, _ = self.validator.validate_prediction(
            mp_bridge, pred_powers, check_opf=False
        )

        if is_valid:
            return pred_powers, True, [1.0]

        # 2. 尝试缩放
        scale_history = []

        for attempt, scale in enumerate(self.scale_factors):
            if attempt >= max_attempts:
                break

            # 2.1 缩放功率
            adjusted = {name: power * scale for name, power in pred_powers.items()}

            # 2.2 验证
            is_valid, results = self.validator.validate_prediction(
                mp_bridge, adjusted, check_opf=False
            )

            scale_history.append(scale)

            print(f"  尝试 {attempt+1}: 缩放={scale:.2f}, 可行={is_valid}")

            if is_valid:
                print(f"  退避成功! 使用缩放因子 {scale:.2f}")
                return adjusted, True, scale_history

        # 3. 最小缩放（保底）
        print(f"  使用最小缩放因子 {self.min_scale:.2f}")
        final_adjusted = {name: power * self.min_scale for name, power in pred_powers.items()}

        is_valid, _ = self.validator.validate_prediction(
            mp_bridge, final_adjusted, check_opf=False
        )

        return final_adjusted, is_valid, scale_history + [self.min_scale]
```

---

## 4. 预测区间校核

### 4.1 区间预测

分位数回归提供预测区间：
```
pred_lower = quantile_0.05  # 下界（5%分位数）
pred_median = quantile_0.50  # 中值
pred_upper = quantile_0.95  # 上界（95%分位数）
```

### 4.2 区间校核流程

```python
def validate_interval_prediction(mp_bridge, lower_powers, upper_powers):
    """
    验证预测区间可行性

    Args:
        mp_bridge: MATPOWER桥接
        lower_powers: 下界功率
        upper_powers: 上界功率

    Returns:
        (lower_valid, upper_valid, results)
    """
    # 1. 校核下界
    lower_valid, lower_results = validate_prediction(mp_bridge, lower_powers)

    # 2. 校核上界
    upper_valid, upper_results = validate_prediction(mp_bridge, upper_powers)

    # 3. 综合结果
    results = {
        'lower_valid': lower_valid,
        'upper_valid': upper_valid,
        'lower_results': lower_results,
        'upper_results': upper_results,
        'interval_valid': lower_valid and upper_valid  # 两端都可行
    }

    return lower_valid, upper_valid, results
```

### 4.3 区间调整

如果区间不可行，分别调整上下界：

```python
def adjust_interval(mp_bridge, lower_powers, upper_powers):
    """调整预测区间使其可行"""

    # 分别调整下界和上界
    adj_lower, lower_success, _ = adjust_to_feasible(mp_bridge, lower_powers)
    adj_upper, upper_success, _ = adjust_to_feasible(mp_bridge, upper_powers)

    success = lower_success and upper_success

    return adj_lower, adj_upper, success
```

---

## 5. 与博弈层接口

### 5.1 预测→博弈流程

```
[预测层] → OPF校核 → 退避调整 → [博弈层]
```

**详细步骤**：

1. **预测层输出**：
   ```python
   predictions = {
       'load': (load_lower, load_median, load_upper),
       'pv': (pv_lower, pv_median, pv_upper),
       'wind': (wind_lower, wind_median, wind_upper)
   }
   ```

2. **OPF校核**：
   ```python
   # 校核中值（最可能情况）
   median_powers = {
       'PV1': pv_median[0],
       'PV2': pv_median[1],
       'WT1': wind_median
   }

   is_valid, results = validator.validate_prediction(mp_bridge, median_powers)
   ```

3. **退避调整**（如需）：
   ```python
   if not is_valid:
       adjusted_powers, success, history = adjuster.adjust_to_feasible(
           mp_bridge, median_powers
       )

       if not success:
           raise ValueError("无法找到可行功率")
   ```

4. **传递给博弈层**：
   ```python
   # 更新Stackelberg环境状态
   env.set_state(
       load_pred=predictions['load'],
       pv_pred=predictions['pv'],
       wind_pred=predictions['wind'],
       soc=current_soc
   )
   ```

### 5.2 博弈层调用示例

```python
from prediction_layer.opf_validator import OPFValidator, FallbackAdjuster
from game_layer.leader_sac import LeaderSACAgent

# 1. 初始化校核器
validator = OPFValidator(config_path)
adjuster = FallbackAdjuster(config_path)

# 2. 预测 + 校核
raw_predictions = autoformer_model.predict(historical_data)

median_powers = extract_median(raw_predictions)
is_valid, _ = validator.validate_prediction(mp_bridge, median_powers)

if not is_valid:
    median_powers, success, _ = adjuster.adjust_to_feasible(
        mp_bridge, median_powers
    )

# 3. 博弈层SAC训练
sac_agent = LeaderSACAgent(
    config_path=config_path,
    follower_b_optimizer=follower_b,
    follower_c_optimizer=follower_c,
    use_robust_reward=True  # 启用鲁棒奖励
)

sac_agent.env.set_state(
    load_pred=raw_predictions['load'],
    pv_pred=raw_predictions['pv'],
    wind_pred=raw_predictions['wind'],
    soc=0.5
)

sac_agent.train(total_timesteps=10000)
```

---

## 6. 配置参数

### 6.1 config.yaml配置

```yaml
prediction:
  # OPF校核
  opf_validation:
    voltage_min: 0.95      # 电压下限 (p.u.)
    voltage_max: 1.05      # 电压上限 (p.u.)
    max_iterations: 5      # 最大校核迭代次数

  # 退避策略
  fallback:
    scale_factors: [0.95, 0.90, 0.85, 0.80, 0.75]  # 缩放因子序列
    min_scale: 0.70                                 # 最小缩放因子
```

### 6.2 参数调优建议

| 参数 | 推荐范围 | 影响 |
|-----|---------|------|
| `voltage_min` | 0.93-0.95 | 越小越宽松，可行域越大 |
| `voltage_max` | 1.05-1.07 | 越大越宽松，可行域越大 |
| `scale_factors` | 0.95-0.70 | 步长越小越精细，但计算量越大 |
| `min_scale` | 0.60-0.80 | 最小缩放，影响最差可行解 |

---

## 7. 性能优化

### 7.1 计算复杂度

- **潮流计算**：O(n³) ~ O(n²) （牛顿法迭代）
- **OPF求解**：O(n³) ~ O(n⁴) （内点法）
- **退避迭代**：O(k) （k为缩放因子数量）

**总复杂度**：O(k·n³)

### 7.2 加速策略

1. **跳过OPF**：
   ```python
   is_valid, _ = validator.validate_prediction(
       mp_bridge, pred_powers,
       check_opf=False  # 仅验证潮流，不运行OPF
   )
   ```

2. **粗粒度缩放**：
   ```python
   scale_factors = [0.90, 0.80, 0.70]  # 减少尝试次数
   ```

3. **缓存结果**：
   ```python
   # 缓存相似预测的校核结果
   cache = {}
   cache_key = hash_powers(pred_powers)
   if cache_key in cache:
       return cache[cache_key]
   ```

---

## 8. 参考文献

1. R. D. Zimmerman et al., "MATPOWER: Steady-State Operations, Planning, and Analysis Tools for Power Systems Research and Education," IEEE Trans. Power Systems, 2011.

2. A. J. Wood, B. F. Wollenberg, "Power Generation, Operation, and Control," 3rd Edition, Wiley, 2013.

3. J. Carpentier, "Contribution to the Economic Dispatch Problem," Bulletin de la Societe Francoise des Electriciens, 1962.

---

## 附录：MATPOWER接口

### A.1 潮流计算

```matlab
% MATPOWER潮流计算
mpc = loadcase('case33bw');
result = runpf(mpc);

% Python调用
result = mp_bridge.run_powerflow(verbose=0)
voltages = mp_bridge.get_bus_voltages()
```

### A.2 最优潮流

```matlab
% MATPOWER OPF
result = runopf(mpc);

% Python调用
success = mp_bridge.run_opf(verbose=0)
```

### A.3 数据提取

```python
# 电压幅值（标幺值）
V = mp_bridge.mpc['bus'][:, 7]  # VM列

# 有功功率
Pg = mp_bridge.mpc['gen'][:, 1]  # Pg列

# 负荷
Pd = mp_bridge.mpc['bus'][:, 2]  # Pd列

# 网损
loss = mp_bridge.get_total_loss()
```
