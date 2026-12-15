# CISPO / GSPO 单机对照实验设计

## 1. 文档目的

本文记录 2026-12-15 这一轮 Qwen3-32B 单机 8 卡 CISPO vs GSPO 对照实验的设计依据：这轮要回答什么、不回答什么，为什么对照臂必须重跑，为什么裁剪窗必须跟着损失模式一起改，以及数据顺序为什么必须固定。

这些约束大多来自实测数据和代码细节，不记下来下次会重复踩。

## 2. 这轮的定位

**回答**：CISPO 在昇腾 + vLLM-Ascend 栈上能否跑通，以及它与 GSPO 在训练前 30 步的早期差异。观察量是 reward 上升速度、`actor/pg_clipfrac`、熵、工具使用率。

CISPO 值得单独测，是因为它是 MiniMax-M4 后训练实际使用的算法（M4 技术报告 §6.2.2），而我们此前所有 32B 实验用的都是 GSPO。

**不回答**：组内优势信号坍缩的完整轨迹。原因见第 6 节——30 步不足以观察到坍缩，这部分结论继续使用 2026-11-26 交付 run 的离线数据。

## 3. 实验组成

| 文件 | 作用 |
|---|---|
| `examples/e2b_agent/run32b_sll_gspo.sh` | GSPO 对照臂 |
| `examples/e2b_agent/run32b_sll_cispo.sh` | CISPO 实验臂 |
| `examples/ascend_extras/gspo_trainer/run_qwen3_32b_fsdp.sh` | 两臂共用的 trainer 脚本，损失相关参数改为环境变量可覆盖 |
| `verl/trainer/ppo/metric_utils.py` | `compute_group_diversity_metrics`，每步上报组内信号坍缩程度 |

两臂配置除下表外完全一致：单机 1 节点 8 NPU、`train_batch_size=32`、`rollout_n=8`（即每步 32 组 × 8 条）、`SP_SIZE=2`、`ROLLOUT_TP=8`、`gpu_memory_utilization=0.15`、30 步、`DATA_SEED=1`。

| | `loss_mode` | `clip_ratio_low` | `clip_ratio_high` |
|---|---|---|---|
| GSPO 臂 | `gspo` | `3e-4` | `4e-4` |
| CISPO 臂 | `cispo` | `10` | `0.2` |

只有 8 卡，两臂串行提交，每臂约 10 小时。

## 4. 为什么对照臂要重跑，而不是复用交付 run

2026-11-26 的 32B 交付 run 也是 GSPO，看起来可以直接当对照组。不行，有两个独立的原因：

**其一，并行配置不同。** 交付 run 是 4 节点 32 卡、`SP_SIZE=4`、`gpu_memory_utilization=0.20`。现在只有 8 卡，对应 `SP_SIZE=2`、`util=0.15`。拿 8 卡的 CISPO 去比 32 卡的 GSPO，算法差异和并行布局差异分不开。

**其二，交付 run 的数据顺序不可复现。** 它是 `data.seed=null` 跑的，详见第 5 节。即使卡位恢复到 32 卡，那条曲线也只能定性参考，不能当严格对照。

第二条比第一条更硬：并行配置可以对齐，已经跑完的随机数据顺序无法还原。

## 5. 数据顺序必须显式固定

`verl/trainer/config/data/legacy_data.yaml` 里：

- `shuffle: True`（默认，两臂脚本都未覆盖）
- `seed: null`（默认）

`create_rl_sampler`（`verl/trainer/ppo/utils.py:158-163`）的逻辑是：`shuffle` 为真时构造 `RandomSampler`，但只有 `seed` 非空才调用 `manual_seed`。

两者组合的后果是**默认配置下每次训练的数据顺序都不同**。不固定 seed，两个臂刷到的题目顺序不一样，CISPO 与 GSPO 的差异里会混进"两臂做的题不同"这一项。

因此 trainer 脚本新增 `DATA_SEED`（默认 1）并透传为 `data.seed`，两臂取同一值。链路为：

```
run32b_sll_{gspo,cispo}.sh  export DATA_SEED
  └→ run_qwen3_32b_fsdp.sh  data.seed=${DATA_SEED}
       └→ config.data.seed
            └→ create_rl_sampler  generator.manual_seed(seed)
```

## 6. 为什么 30 步看不到组内坍缩

把交付 run 保存的 rollout（第 1/20/40/60/80/100 步，每步 256 条 = 32 组 × 8）按 `compute_group_diversity_metrics` 的同一定义离线回放：

| step | 零方差组占比 | 其中全对 | 其中全错 | 组内 reward std 均值 | 平均得分 |
|---:|---:|---:|---:|---:|---:|
| 1 | 18.8% | 0% | 18.8% | 0.370 | 0.234 |
| 20 | 12.5% | 9.4% | 3.1% | 0.401 | 0.691 |
| 40 | 34.4% | 34.4% | 0% | 0.265 | 0.875 |
| 60 | 43.8% | 43.8% | 0% | 0.227 | 0.891 |
| 80 | 59.4% | 59.4% | 0% | 0.159 | 0.922 |
| 100 | 87.5% | 87.5% | 0% | 0.051 | 0.938 |

两个要点：

**第 20 步（12.5%）比第 1 步（18.8%）还低**，上升要到第 40 步才显现。30 步落在 12%–25% 区间内，而每步只有 32 个组，一个组就是 3.1 个百分点，这点变化与噪声无法区分。

**坍缩方向发生了反转。** 第 1 步的 18.8% 全部是"全错"（题目太难），第 20 步之后全错归零，第 40 步起 100% 是"全对"。这说明是任务饱和，不是训练失败——GSM8K 在第 40 步就被做穿，此后三分之一到七分之六的 rollout 算力在产生零梯度。

这也和工具使用崩塌是同一个根因：GSM8K 不用工具也能做对，所以模型既学会了不调工具（使用率 94% → 9%），也把题全做对（零方差组 12.5% → 87.5%）。方向恰好与 M4 §6.2.3 相反——M4 要用轮数惩罚压住"调工具太多"，我们的任务则根本不需要工具。

结论：目标 A 的结论用上表即可，不需要为它再花 20 小时跑一条更短更弱的曲线。本轮的零方差组指标照常每步记录，作为背景数据，不作为结论依据。

## 7. 裁剪窗为什么必须跟着损失模式一起改

这是本轮唯一一处"非单变量"的改动，必须如此。

verl 的 CISPO 实现（`verl/trainer/ppo/core_algos.py`，`compute_policy_loss_cispo`）把 **token 级**重要性比值夹到 `[1 - clip_ratio_low, 1 + clip_ratio_high]`，再对夹过的值做 stop-gradient，最后乘上 `log π_θ`：

```python
clipped_ratio = torch.clamp(ratio, 1 - clip_ratio_low, 1 + clip_ratio_high)
clipped_ratio_sg = clipped_ratio.detach()
pg_losses = -clipped_ratio_sg * advantages * log_prob
```

trainer 脚本的默认值 `3e-4 / 4e-4` 是为 GSPO 准备的：GSPO 作用在**序列级**比值上，该比值本就接近 1，窄窗是合理的。

同样的窄窗套到 CISPO 的 token 级比值上，`ratio` 会被夹进 `[0.9997, 1.0004]`，几乎每个 token 都命中裁剪。由于被夹的值随即 stop-grad，`clipped_ratio_sg ≈ 1`，目标函数退化为 `-A · log π_θ`——没有任何重要性修正的 REINFORCE。它不会报错，也不会崩，只是悄悄不再是 CISPO。

这与此前 8B GRPO 臂被压弱是同一个陷阱：当时也是直接继承了 GSPO 的 `3e-4` 窗去跑 token 级 PPO-clip。

因此 CISPO 臂按 `examples/cispo_trainer/README.md` 的取值配置：

- `clip_ratio_low=10`，下界为 `1 - 10 = -9`，恒不生效，等同只做上界裁剪；
- `clip_ratio_high=0.2`，上界 `1.2`。

**论文表述须如实写成"损失模式连同其配套裁剪语义一起变化，`loss_agg_mode` 及其余全部固定"**，不能写成单变量对照。

### 归一化口径的已知偏差

两臂的 `loss_agg_mode` 都保持 `seq-mean-token-mean`，与对照臂一致。这与 M4 §6.2.2 不同：M4 的 CISPO 按总 token 数归一化（"The normalization by the total number of tokens weights all tokens equally"），对应 verl 的 `token-mean`。

脚本保留 `LOSS_AGG_MODE` 开关。置为 `token-mean` 可忠实复现 M4，但与 GSPO 臂的差异就不止一项了。本轮选择与对照臂对齐，因为"CISPO 是否可用"比"是否逐字复现 M4"更优先。

## 8. 组内多样性指标

`compute_group_diversity_metrics` 每步上报：

| 指标 | 含义 |
|---|---|
| `group/zero_variance_frac` | 组内 reward 无差异的组占比，这类组消耗 rollout 算力但不产生梯度 |
| `group/all_correct_frac` | 因全部答对而坍缩 |
| `group/all_wrong_frac` | 因全部答错而坍缩 |
| `group/reward_std/mean` | 组内 reward 标准差均值，上述比例的连续形式 |
| `group/size/{mean,min}` | 组大小。因基础设施原因掉落的轨迹会缩小组，进而移动存活轨迹所比较的基线 |

全对与全错必须分开统计，因为两者的对策相反：前者说明任务太简单，后者说明任务太难或奖励逻辑有误。第 6 节的方向反转就只有拆开才能看见。

该指标同时服务于 M4 对照论证：M4 的 advantage、分位数长度/轮数惩罚（§6.2.3）、MOPD 配比权重（§6.3.2）全部是组内相对量。交付 run 第 100 步有 87.5% 的组对这三个机制同时失效。

## 9. 提交前检查

1. **E2B 可用性**。两臂均为 agentic run，脚本会先执行 `python -m verl.experimental.agent_loop.tools.e2b_preflight`，E2B 不通则直接失败。2026-12-10 曾出现 E2B dev 集群返回 `503 ServiceBusy` 共 1531 次，而训练未停、照常完成 6 次参数更新——这正是必须先过 preflight 的理由。
2. **先看 GSPO 臂第 1 步的 `actor/pg_clipfrac`**。若接近 1.0，说明 `3e-4` 窗在单机配置下连 GSPO 自身都裁过头了，两臂的裁剪都需要重新确定。这一检查只需几分钟，可避免白跑 20 小时。
3. 两臂串行提交，GSPO 臂完成后再提交 CISPO 臂。

## 10. 相关材料

- MiniMax-M4 技术报告 §6.1–6.4（后训练）、§7（局限）
- `examples/cispo_trainer/README.md`：CISPO 裁剪取值出处
- `verl/trainer/ppo/core_algos.py`：`compute_policy_loss_cispo`
- `verl/trainer/ppo/utils.py`：`create_rl_sampler`，seed 消费位置
