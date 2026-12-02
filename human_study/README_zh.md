# Push-T 鼠标遥操作人因实验 (human-in-the-loop study)

用鼠标推 T 形块到绿色目标。三种辅助模式各一个 block，顺序按被试编号自动平衡（拉丁方，6 种顺序轮换）：

| 模式 | 含义 |
|---|---|
| `none` | 纯遥操作：机器人直接跟鼠标 |
| `fixed:0.1` | 固定 γ=0.1 的 partial diffusion（Yoneda et al. 2023）|
| `adaptive:2` | 论文里的自适应 copilot，c=2 |

每个 block 内混合两种扰动：`n`（无）和 `t20`（20 px 手抖，模拟论文的 tremor）；也可以改成 `b40`（40 px 恒定偏差）。
被试只看到 “Mode A / B / C”，不知道哪个是哪个。

## 1. 安装（Windows + Anaconda，一次性）

打开 **Anaconda Prompt**：

```bat
conda create -n hstudy python=3.11 -y
conda activate hstudy
:: 有 NVIDIA 显卡：
pip install torch --index-url https://download.pytorch.org/whl/cu121
:: 没有 NVIDIA 显卡（只用 CPU）：
:: pip install torch --index-url https://download.pytorch.org/whl/cpu
cd /d E:\essay\human_study
pip install -r requirements.txt
```

然后双击 `setup_models.bat`。它会从 `E:\essay\kaggle\dp-shared-autonomy.zip` 里取出两个模型文件，放到 `dp_robust\models\`。

注意版本：`diffusers==0.11.1`、`pymunk==6.11.1` 必须是这两个版本。新版本会报错，这一点已在干净环境里验证过。

## 2. 先自测

```bat
conda activate hstudy
cd /d E:\essay\human_study
run_test.bat
```

启动时控制台会打印一行：`device=... plan time: fixed ... ms, adaptive ... ms`。

- **plan time < 150 ms**：很好，辅助几乎没有延迟。
- **150–400 ms**：可以用。每 tick 执行的是 1–4 tick 之前的规划。
- **> 400 ms**：辅助会明显“慢半拍”。可以试 `--own-steps 6`，或者换有 GPU 的电脑。

每个 trial 结束后，控制台打印 `hz=`（实际控制频率，应接近 10）和 `plan_age=`（规划延迟，单位 tick）。

## 3. 正式实验

双击 `run_study.bat`，输入被试编号（P01、P02…）。流程如下：

1. **3 次练习**：无辅助、无扰动。
2. **3 个 block**：每个 8 个 trial（4 个 layout × 2 种扰动），每个 trial 最多 45 s。
   - 光标移到蓝色圆点上即开始计时。
   - 覆盖率 ≥ 95%（与论文相同标准）即成功。
3. **每个 block 后**：在程序内答 4 道 1–7 分题（控制感、帮助度、意图一致、挫败感）。

全程大约 25–30 分钟。按键说明：

- `R`：重做当前 trial（记为 aborted）。
- `ESC`：保存并退出。用同一编号重新运行，会跳过已完成的 trial，接着做。

## 4. 数据

数据保存在 `dp_robust\study_data\<被试>\`：

- `steps.csv`：每 tick 一行，包括鼠标、扰动后命令、执行动作、物体位姿、覆盖率、γ_eff、规划延迟。
- `trials.csv`：每 trial 一行，包括成功与否、用时、最大覆盖率、路径长度、执行动作与鼠标的偏差。
- `ratings.csv`：问卷。
- `session.json`：参数、顺序、软件版本。

双击 `analyze.bat` 生成汇总，输出到 `dp_robust\study_summary\`。内容包括：

- 各条件的成功率（Wilson CI）和中位用时；
- “执行 vs 鼠标”偏差（即人因版的 intent deviation）；
- 问卷中位数；
- ≥2 名被试时的 Friedman 检验；
- 一张图。

## 5. 与仿真实验的差别（写论文时要说明）

- **采样器**：为了在普通电脑上实时运行，copilot 用的是确定性 DDIM。自身规划 10 步；partial 去噪按相同步密度，最少 2 步。仿真里用的是 100 步 DDPM。有 GPU 时可以加 `--sampler ddpm`，用与仿真完全一致的采样器，但需要确认 plan time 足够快。
- **操作者命令块**：人的命令只有当前鼠标位置。命令块 = 过去 1 tick 的命令 + 当前位置保持 14 tick（`--future-cmd hold`）。也可以选 `extrapolate`（按速度外推）。
- **异步规划**：copilot 在后台线程里尽快重规划。每个 tick 执行最新规划中对应时刻的动作。自适应方法的偏差 EMA 按经过的 tick 数折算，使时间常数与仿真（每 8 tick 一次、λ=0.8）一致。
- **扰动**：扰动加在鼠标上，每 tick 一次。仿真中是加在每个命令块上。

## 常用参数

```text
--conditions none,fixed:0.1,adaptive:2   条件列表
--perturb n,t20                          扰动（n / t<px> / b<px>）
--trials 4                               每种扰动每个 block 的 trial 数
--practice 3                             练习次数
--max-time 45                            每个 trial 的秒数
--device cpu|cuda                        默认自动
--show-cursor-marker                     画出鼠标原始位置（调试用）
```
