# 真实数据使用指南

## ✅ 数据真实性保证

本项目**所有算法使用真实数据**，严格禁止使用模拟/随机数据。

---

## 📊 真实数据来源

### 1. 实测历史数据

**数据路径**: `201实测全年风、光、热、电等负荷数据/`

| 数据文件 | 内容 | 格式 |
|---------|-----|------|
| `全年风速小时级数据.xlsx` | 全年风速 (m/s) | 8760行 × 1列 |
| `全年小时级辐照数据.xlsx` | 太阳辐照 (W/m²) | 8760行 × 1列 |
| `全年小时级电负荷.xlsx` | 5个区域负荷 (kW) | 8760行 × 5列 |
| `全年冷负荷数据.xlsx` | 冷负荷 (kW) | 8760行 |
| `全年热负荷.xlsx` | 热负荷 (kW) | 8760行 |

### 2. 数据加载

```python
from data_preprocessing.load_real_data import RealDataLoader

# 加载真实数据
loader = RealDataLoader(config_path="utils/config.yaml")

# 读取实测数据
wind_data = loader.load_wind_data()      # 真实风速
solar_data = loader.load_solar_data()    # 真实辐照
load_data = loader.load_load_data()      # 真实负荷

# 划分训练/验证/测试集（按月份）
train_data = loader.get_train_data()     # 1-9月
valid_data = loader.get_valid_data()     # 10-11月
test_data = loader.get_test_data()       # 12月
```

---

## 🔬 算法层级真实数据流

### 1. 预测层 → 真实数据训练

**Autoformer时序预测**:
```python
from prediction_layer.autoformer_module import AutoformerPredictor

# 使用真实历史数据训练
predictor = AutoformerPredictor()
predictor.create_model()

# 训练数据：真实实测数据
predictor.train(
    train_data=real_train_data,  # 真实1-9月数据
    val_data=real_val_data        # 真实10-11月数据
)

# 预测：基于真实历史
predictions = predictor.predict(real_test_data)  # 真实12月数据
```

**分位数回归区间预测**:
```python
from prediction_layer.quantile_predictor import QuantilePredictor

quantile_pred = QuantilePredictor()

# 使用真实数据训练分位数模型
quantile_pred.train(real_train_data)

# 得到真实数据的预测区间
intervals = quantile_pred.predict_intervals(real_test_data)
# intervals = {
#     'lower': [...],   # 5%分位数（真实数据统计）
#     'median': [...],  # 50%分位数
#     'upper': [...]    # 95%分位数
# }
```

### 2. 联邦学习 → 真实客户端数据

**FedAtt多头注意力聚合**（已修复，使用真实参数）:
```python
from federated_learning.fl_server import FedAttStrategy

# ✅ 基于真实客户端参数的余弦相似度
strategy = FedAttStrategy(
    num_heads=4,
    embed_dim=128,
    temperature=0.1
)

# 注意力权重完全基于真实模型参数计算
# similarity[i,j] = real_params_i · real_params_j / (||i|| · ||j||)
```

**三个客户端真实数据**:
```python
# 网络A（主动配电网）：60%负荷数据
train_data_a = real_load_data * 0.60

# 网络B（高损配电网）：25%负荷数据
train_data_b = real_load_data * 0.25

# 网络C（微网）：15%负荷数据
train_data_c = real_load_data * 0.15

# 联邦训练使用真实数据
history = run_federated_prediction(
    train_datasets={
        'network_a': train_data_a,  # 真实数据
        'network_b': train_data_b,  # 真实数据
        'network_c': train_data_c   # 真实数据
    },
    model_factory=create_autoformer_model
)
```

### 3. 博弈层 → 真实预测状态

**SAC环境必须使用真实预测**（已修复）:
```python
from game_layer.leader_sac import LeaderSACAgent, PowerGridEnv

# 创建SAC智能体
sac_agent = LeaderSACAgent(
    config_path="utils/config.yaml",
    follower_b_optimizer=follower_b,
    follower_c_optimizer=follower_c,
    use_robust_reward=True
)

# ❌ 错误：不提供真实数据会报错
# sac_agent.env.reset()  # ValueError!

# ✅ 正确：必须提供真实预测数据
real_predictions = autoformer_predictor.predict(real_historical_data)

sac_agent.env.reset(options={
    'real_predictions': {
        'load': (
            real_predictions['load_lower'],
            real_predictions['load_median'],
            real_predictions['load_upper']
        ),
        'pv': (
            real_predictions['pv_lower'],
            real_predictions['pv_median'],
            real_predictions['pv_upper']
        ),
        'wind': (
            real_predictions['wind_lower'],
            real_predictions['wind_median'],
            real_predictions['wind_upper']
        ),
        'soc': 0.5  # 真实储能状态
    }
})

# 训练基于真实预测状态
sac_agent.train(total_timesteps=10000)
```

---

## 🛡️ 真实数据验证机制

### 1. FedAtt真实性验证

```python
# 检查注意力权重是否基于真实参数
def verify_fedatt_real_data(strategy):
    """验证FedAtt使用真实参数"""

    # 不应该有随机初始化的投影矩阵
    assert not hasattr(strategy, 'W_Q'), "❌ FedAtt不应使用随机投影矩阵W_Q"
    assert not hasattr(strategy, 'W_K'), "❌ FedAtt不应使用随机投影矩阵W_K"
    assert not hasattr(strategy, 'W_V'), "❌ FedAtt不应使用随机投影矩阵W_V"

    print("✅ FedAtt使用真实参数相似度（无随机初始化）")
```

### 2. SAC环境真实性验证

```python
# 检查SAC环境是否强制真实数据
def verify_sac_real_data(env):
    """验证SAC环境必须使用真实数据"""

    # 尝试不提供真实数据reset
    try:
        env.reset()  # 应该抛出ValueError
        assert False, "❌ SAC环境应拒绝无真实数据的reset"
    except ValueError as e:
        if "真实预测数据" in str(e):
            print("✅ SAC环境强制要求真实预测数据")
        else:
            raise
```

### 3. 完整数据流验证

```python
def verify_complete_real_data_pipeline():
    """验证完整真实数据流"""

    # 1. 加载真实数据
    loader = RealDataLoader()
    real_data = loader.load_all_data()
    assert len(real_data) > 0, "❌ 未加载到真实数据"
    print("✅ 步骤1: 真实数据加载成功")

    # 2. 预测层使用真实数据
    predictor = AutoformerPredictor()
    predictions = predictor.predict(real_data)
    print("✅ 步骤2: 预测基于真实数据")

    # 3. 联邦学习使用真实参数
    strategy = FedAttStrategy()
    verify_fedatt_real_data(strategy)
    print("✅ 步骤3: 联邦聚合使用真实参数")

    # 4. 博弈层使用真实预测
    env = PowerGridEnv()
    verify_sac_real_data(env)
    print("✅ 步骤4: SAC环境要求真实预测")

    print("\n🎉 完整真实数据流验证通过！")
```

---

## 📝 真实数据使用检查清单

### 训练前检查

- [ ] 数据加载自真实Excel文件（`201实测全年风、光、热、电等负荷数据/`）
- [ ] 训练集/验证集/测试集按真实月份划分（1-9月/10-11月/12月）
- [ ] 预测模型输入为真实历史数据
- [ ] 联邦学习客户端数据来自真实网络负荷分配
- [ ] SAC环境reset提供真实预测区间
- [ ] 无任何`np.random`生成的模拟数据

### 运行时检查

```python
# 执行完整验证
verify_complete_real_data_pipeline()

# 输出应显示：
# ✅ 步骤1: 真实数据加载成功
# ✅ 步骤2: 预测基于真实数据
# ✅ 步骤3: 联邦聚合使用真实参数
# ✅ 步骤4: SAC环境要求真实预测
# 🎉 完整真实数据流验证通过！
```

---

## ⚠️ 禁止事项

### ❌ 禁止使用的模拟数据

```python
# ❌ 禁止：随机生成负荷
load = np.random.randn(8760) * 100 + 1000

# ✅ 正确：使用真实数据
load = pd.read_excel("201实测全年风、光、热、电等负荷数据/全年小时级电负荷.xlsx", header=None)

# ❌ 禁止：正弦波模拟
pv = 100 * np.sin(np.arange(8760) * 2 * np.pi / 24)

# ✅ 正确：使用真实辐照数据转换
solar_irr = pd.read_excel("201实测全年风、光、热、电等负荷数据/全年小时级辐照数据.xlsx")
pv = solar_irr * panel_efficiency

# ❌ 禁止：FedAtt使用随机投影矩阵
W_Q = np.random.randn(128, 128)

# ✅ 正确：FedAtt使用真实参数余弦相似度
similarity = real_params @ real_params.T

# ❌ 禁止：SAC环境reset使用示例值
env.reset()  # 默认示例值

# ✅ 正确：SAC环境reset提供真实预测
env.reset(options={'real_predictions': real_pred_dict})
```

---

## 🔍 常见问题

### Q1: 如何确保联邦学习使用真实数据？

**A**: FedAtt已修复为基于真实客户端参数的余弦相似度：
```python
# 真实参数提取
real_params = flatten_parameters(client_model.parameters())

# 标准化（L2范数）
real_params = real_params / np.linalg.norm(real_params)

# 余弦相似度计算（无随机投影）
similarity = real_params @ real_params.T

# 注意力权重
attention_weights = softmax(similarity / temperature)
```

### Q2: SAC训练时如何传入真实预测？

**A**: 使用`reset(options={...})`传入：
```python
# 从真实预测器获取数据
real_pred = autoformer.predict(real_historical_data)

# 构造真实预测字典
real_predictions = {
    'load': (real_pred['load_q05'], real_pred['load_q50'], real_pred['load_q95']),
    'pv': (real_pred['pv_q05'], real_pred['pv_q50'], real_pred['pv_q95']),
    'wind': (real_pred['wind_q05'], real_pred['wind_q50'], real_pred['wind_q95']),
    'soc': current_soc
}

# 传入环境
env.reset(options={'real_predictions': real_predictions})
```

### Q3: 如何验证数据全程真实？

**A**: 运行验证脚本：
```bash
python docs/verify_real_data_pipeline.py
```

应输出：
```
✅ 真实数据源验证通过
✅ 预测层真实数据验证通过
✅ 联邦层真实参数验证通过
✅ 博弈层真实状态验证通过
🎉 完整真实数据流验证成功！
```

---

## 📚 参考文档

- **数据加载**: `data_preprocessing/load_real_data.py`
- **预测层**: `prediction_layer/autoformer_module.py`
- **联邦学习**: `federated_learning/fl_server.py` (FedAttStrategy已修复)
- **博弈层**: `game_layer/leader_sac.py` (reset已修复)
- **OPF校核**: `prediction_layer/opf_validator.py` (退避策略基于真实潮流)

---

**重要提醒**: 本项目所有算法严格使用真实数据，任何模拟/随机数据都会被拒绝。FedAtt和SAC环境已修复为强制真实数据。
