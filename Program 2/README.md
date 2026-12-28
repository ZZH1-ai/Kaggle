# 员工离职预测（Kaggle Playground S6E12）

## 项目简介
本项目为 Kaggle Playground S6E12 员工离职预测竞赛的合作项目。任务是根据员工的人口统计、工作年限、岗位、收入等特征，预测员工是否离职（`attrition`，二分类），评价指标为 **AUC**。

## 数据整理
- 数据加载：读取 `train.csv` 与 `test.csv`；
- 缺失值检查：对训练集和测试集分别执行 `isnull().sum()`，确认无缺失值；
- 类别特征识别：筛选 `object` / `category` 类型列，确认训练集与测试集的类别集合一致，避免未见类别导致编码错位；
- 类型转换：将类别列转为 `category` 类型，便于 LightGBM 等模型直接处理；
- 标签转换：将 `attrition` 的 `Yes/No` 转为 `1/0`，用于模型训练与 AUC 评估。

## 验证方法
- 固定 5 折分层交叉验证：`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`；
- 分层抽样保证每折正负样本比例稳定；
- 所有模型调参与融合使用同一套折分和 `random_state=42`，保证结果可复现；
- 每折使用 AUC 早停（`early_stopping_rounds=100`），防止树模型过拟合。

## 模型与结果
| 模型 | 关键配置 | OOF AUC |
| :--- | :--- | :---: |
| LightGBM Base | `num_leaves=15`、`min_child_samples=300`、`lr=0.02` | 0.83544 |
| LightGBM v2 | + 行/列采样正则（`subsample=0.8`、`subsample_freq=1`、`colsample_bytree=0.8`） | 0.83580 |
| CatBoost（初始） | `depth=4`、`iterations=3000`、One-Hot/CTR | 0.83589 |
| CatBoost v2 | `depth=4`、`iterations=5000`、`lr=0.03`、One-Hot/CTR | 0.83598 |
| XGBoost | `max_depth=3`、`min_child_weight=300`、二阶正则 | **0.83609** |
| Blend（等权概率融合） | 三模型等权概率平均 | 0.836239 |

### LightGBM
- **Base**：初始浅层强正则配置（`num_leaves=15`、`min_child_samples=300`、`learning_rate=0.02`），OOF AUC **0.83544**；
- **v2**：在 Base 基础上增加行/列采样正则（`subsample=0.8`、`subsample_freq=1`、`colsample_bytree=0.8`），OOF AUC 提升至 **0.83580**（+0.00036）。

### CatBoost
- 对称树 + One-Hot/CTR 处理类别特征；初始 `iterations=3000` 时 OOF AUC 为 **0.83589**，但 `best_iter` 接近上限、早停未充分触发；
- 提高上限至 `iterations=5000` 并调高学习率至 0.03 后，OOF AUC 达到 **0.83598**（+0.00009），`best_iter` 分布在 2239–3882，确认早停正常触发。

### XGBoost
- 采用 depth-wise 生长，`max_depth=3`、`min_child_weight=300`、`subsample=0.8`、`colsample_bytree=0.8`、`reg_alpha=0.1`、`reg_lambda=0.1`；
- OOF AUC 达到 **0.83609**，为三个单模型中最高；`best_iter` 接近 3000，部分折未触发早停。

### Blend
- 三种等权融合方式对比：概率平均（**0.836239**）、Logit 平均（0.836236）、排名平均（0.836235）；
- 模型间相关性很高（>0.995，LGB 与 XGB 最高约 0.998），融合增益较小；
- 最终采用**等权概率平均**，OOF AUC **0.836239**（相对最佳单模型 XGB 提升 +0.000150）；
- 最终提交文件：`submission_baseline_blend.csv`。

## 特征工程检查
在数据副本上检查数值特征 Pearson 相关性（阈值 `|r| > 0.7`），仅发现 3 组天然业务层级相关：
- `years_at_company` vs `total_working_years`：0.8174
- `age` vs `total_working_years`：0.7669
- `job_level` vs `monthly_income`：0.7613

其余数值特征相关性均低于 0.7，特征不冗余；合成表格特征已较稠密，继续手工构造高阶交互收益很小且易引入噪声，因此最终停在“原始特征 + 三模型固定 5 折 + 等权概率融合”的干净基线。


## 个人参与备注
本项目为两人合作完成。本人主要参与与负责的模型为：LightGBM, XGBoost. Blend由团队另位成员独立完成。 
