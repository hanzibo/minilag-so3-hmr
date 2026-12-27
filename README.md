# MiniLag-SO3-HMR

**即插即用、严格因果（0 帧前瞻）、零训练权重**的 $SO(3)$ 李群自适应去抖滤波器（`MiniLag-v3-SO3`），面向单目三维人体重建（SMPL / SMPL-X HMR）实时与离线后处理。仅依赖 `numpy` 与 `scipy`，CPU 单帧耗时约 **0.44 ms**（24 关节）。

---

## 1. 为什么不用传统 One-Euro？

One-Euro（Casiez et al., CHI 2012）在 HMR 实时去抖中广泛使用，但在高动态人体动作下存在明显局限：
- **起步与波峰折返粘滞**：其截止频率仅由速度驱动（$f_c = f_{\min} + \beta|\hat{v}|$）。当人体**刚起步**或**到达大幅度动作极值点折返**时，瞬时速度 $|\hat{v}| \approx 0$ 而加速度 $|\hat{a}|$ 极大，One-Euro 误判为“静止”并锁死最低带宽，产生明显拖影；
- **高速滞后与大幅度削峰**：为了压低高频抖动，往往伴随 `17~20 ms` 以上的高速末端延迟与 `4~6%` 以上的动作峰值压缩，导致 PA-MPJPE / PVE 明显恶化。

## 2. 原论文致谢与说明

本项目的核心滞后补偿思想参考并改进自 **Minilag Filter**：
> Xiuqiang Song, Weijian Xie, Jiachen Li, Nan Wang, Fan Zhong, Guofeng Zhang, Xueying Qin.  
> **"Minilag Filter for Jitter Elimination of Pose Trajectory in AR Environment"**, *IEEE ISMAR 2023*, pp. 950–959. DOI: `10.1109/ISMAR59233.2023.00111`.

原版 Minilag 面向 AR 6-DoF 刚体跟踪设计，直接迁移到多关节 HMR 高动态动作时会出现严重的**急停超幅（Overshoot）**与 6D 旋转插值失真。本项目针对 SMPL / SMPL-X 人体运动学做了系统调优。

## 3. 针对原版 MiniLag 的 3 点核心调优

1. **$SO(3)$ 李群测地线滤波 + 速度/加速度双驱动带宽**：直接在 $SO(3)$ 流形切空间 $\mathfrak{so}(3)$ 内通过 $\log/\exp$ 映射估计角速度 $\omega$ 与角加速度 $\alpha$，采用双驱动带宽 $f_c = f_{\min} + \beta_v\|\hat{\omega}\| + \beta_a\|\hat{\alpha}\|$，在起步与波峰折返瞬间（$|\omega|\approx 0, |\alpha|$ 极大）即时拉高带宽，彻底消除粘滞与大角度 6D 畸变。
2. **ADRC 非线性新息增益 + $C^\infty$ 折返防过冲刹车**：引入自抗扰控制（ADRC）风格的平滑非线性新息增益（小噪声强滤除、大突变零滞后跟上），并在预测速度与切空间新息反向（急停/折返）时触发 $\tanh$ 光滑刹车，将原版 MiniLag 的**真急停超幅 `DSO` 暴降 92%**（`6.89 mm → 0.57 mm`）。
3. **二阶临界阻尼根平移滤波（`CritDampedVecFilter`）**：针对相机系 3D 根平移深度噪声大的特性，引入阻尼比 $\zeta=1.0$ 的二阶临界阻尼向量滤波，将根平移加速度误差从 `31.55 m/s²` 压至 **`10.17 m/s²`**（接近非因果 5Hz 巴特沃斯的 `9.39 m/s²`）。

---

## 4. 全量 AIST++ `pose_test` 横向对比（137 序列 · 42,090 帧）

前端：FAB-L（全量 137 条测试序列，29.97 fps），统一对比经典精度/平滑指标与 3 项动态失真指标（详见 `minilag_so3/metrics.py`）：
- **`tau_end`**：高速段末端 4 关节（双腕+双踝）亚毫秒最优平移滞后（vs Raw）；
- **`DSO`**：定向真急停超幅（仅度量冲过参考最远停止点的物理过冲，零滞后误报）；
- **`PEA_cmp`**：容忍 $\pm 3$ 帧滞后的峰-谷突出度单侧削峰压制率。

| 方法 | 因果性 | MPJPE ↓ (mm) | PA-MPJPE ↓ (mm) | PVE ↓ (mm) | Accel ↓ (m/s²) | Jitter ↓ | RootAcc ↓ (m/s²) | **`tau_end`** | **`DSO` (P95)** | **`PEA_cmp`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Raw (FAB-L)** | 原始 | `56.92` | `35.15` | `66.64` | `21.36` | `10.22` | `31.55` | `0.00 ms` | `0.00 (0.00)` | `0.00%` |
| **One-Euro** (`mc=1.0, b=5.0`) | 因果 | `60.48` | `38.19` | `70.66` | `15.38` | `6.10` | `13.38` | `+19.59 ms` | `1.26 (7.63)` | `4.71%` |
| **One-Euro** (`mc=2.0, b=5.0` 扫参最优) | 因果 | `59.42` | `37.32` | `69.45` | `14.99` | `5.96` | `14.21` | `+17.28 ms` | `0.84 (5.11)` | `4.31%` |
| **MiniLag 原版** (`tuned`) | 因果 | `58.56` | `36.63` | `68.26` | `16.00` | `6.46` | `16.17` | `+7.64 ms` | `6.89 (19.44)` | `0.94%` *(过冲)* |
| **`MiniLag-v3-SO3` (Fast)** | **因果** | **`57.36`** | **`35.40`** | **`67.09`** | `16.68` | `7.19` | **`10.17`** | **`+6.34 ms`** | **`0.57 (3.56)`** | **`2.18%`** |
| **`MiniLag-v3-SO3` (Opt 默认)** | **因果** | **`57.79`** | **`35.71`** | **`67.56`** | **`15.57`** | **`6.46`** | **`10.17`** | **`+9.54 ms`** | **`0.57 (3.64)`** | **`2.93%`** |
| **`MiniLag-v3-SO3` (Balanced)** | **因果** | `58.19` | `36.02` | `68.03` | **`14.99`** | **`6.06`** | **`10.17`** | `+11.71 ms` | **`0.62 (3.94)`** | `3.43%` |
| **Butterworth 7Hz** (`filtfilt`) | 非因果 | `56.17` | `34.46` | `65.70` | `11.62` | `3.57` | `12.76` | `-0.04 ms` | `0.65 (3.58)` | `2.63%` |
| **Butterworth 5Hz** (`filtfilt`) | 非因果 | `55.69` | `34.06` | `65.14` | `10.09` | `2.69` | `9.39` | `-0.05 ms` | `0.69 (4.02)` | `4.45%` |
| **SmoothNet W=32** (官方权重) | 非因果 | `60.65` | `39.68` | `71.61` | `10.35` | `1.84` | `31.57` | `+9.09 ms` | `1.64 (9.15)` | `22.95%` *(重度削峰)* |

### 帕累托前沿（One-Euro 扫参 vs MiniLag-v3-SO3 扫参 vs Butterworth / SmoothNet）

![AIST++ 137 序列帕累托前沿](assets/pareto_aistpp_test.png)

---

## 5. 双机实拍硬件验证（Orbbec Gemini 336L + 3D 光学标记小球）

为验证真实工业/消费级相机下的去抖、延迟与超幅表现，使用两台外参标定的 **Orbbec Gemini 336L**（30 fps）录制了 **10 段高动态实拍序列**（5 次右臂侧抬急停 + 5 次右臂侧抬急回，共 1,500 帧），并在右手腕粘贴光学反射标记小球，经双目三角化获得相机 A 坐标系下的 3D 物理真值轨迹（`FAB-H` 经标定内参 $K_A$ 去畸变后推理，实测手腕与小球 $y$ 轴相关系数 `0.9963~0.9999`）：

| 方法 | 因果性 | W-RMSE ↓ (mm) | W-AccE ↓ (m/s²) | **Δτ_fl ↓ (ms)** | **DSO(停) (mm)** *(GT=24.55)* | **PEA(回) ↓ (%)** | **τ_pk(回) ↓ (ms)** | **StatJit ↓ (m/s³)** | RootAcc ↓ (m/s²) | 2DDrft (px) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Raw (FAB-H)** | 原始 | `29.74` | `4.74` | `+0.0` | `27.02` | `+0.00%` | `+12.6` | `445.85` | `7.50` | `0.00` |
| **One-Euro** (`2.0, 5.0`) | 因果 | `33.06` | `2.70` | `+16.5` | `21.58` | `+0.59%` | `+22.6` | `167.32` | `1.97` | `0.73` |
| **One-Euro** (`1.0, 0.05`) | 因果 | `89.74` | `3.47` | `+100.9` | `1.92` | `+11.36%` | `+102.7` | `151.40` | `1.43` | `2.10` |
| **`MiniLag-v3-SO3`** | **因果** | **`30.90`** | **`3.00`** | **`+11.9`** | **`23.76`** | **`-0.15%`** | **`+19.6`** | **`157.07`** | **`1.36`** | **`0.81`** |
| **Butterworth 5Hz** | 非因果 | `27.45` | `2.56` | `+0.7` | `26.98` | `-0.04%` | `+12.9` | `151.52` | `1.57` | `0.51` |
| **SmoothNet W=32** | 非因果 | `35.16` | `3.09` | `+14.2` | `33.69` *(过冲)* | `+5.54%` *(削峰)* | `+31.3` | `407.22` | `7.49` | `1.82` |

- **去抖达标**：静止保持段全身 Jerk 下降 **64.8%**（`445.85 → 157.07 m/s³`），距离非因果 Butterworth 仅差 3.7%；骨盆根加速度下降 **81.9%**（`7.50 → 1.36 m/s²`）。
- **低延迟 + 零超幅 + 零削峰**：相对 Raw 仅新增 **`+11.9 ms`**（0.36 帧）因果延迟；急停超幅（`23.76 mm`）紧贴人体手臂真实物理回弹（`24.55 mm`，零滤波额外超幅）；急回峰值削峰 **`-0.15%`**，2D 重投影漂移仅 **`0.81 px`**。

![实拍右手腕轨迹 vs 3D 光学小球真值](assets/real_wrist_trajectories.png)

![实拍 10 序列核心指标对比](assets/real_metrics_summary.png)

实拍 2×3 叠加对比视频（绿圈 = 3D 光学小球真值投影，紫点 = 滤波后 SMPL 右手腕投影）：
- 右臂侧抬急停：[real_demo_abrupt_stop_round1.mp4](assets/videos/real_demo_abrupt_stop_round1.mp4)
- 右臂侧抬急回：[real_demo_abrupt_return_round1.mp4](assets/videos/real_demo_abrupt_return_round1.mp4)

---

## 6. 5 段大幅度舞蹈对比视频（FAB-H 实跑）

每段视频均为 2×3 同步对比（上排：`Original` | `FAB-H Raw` | `One-Euro`；下排：`MiniLag-v3-SO3` | `Butterworth 5Hz` | `SmoothNet W=32`）：

| 舞种 | AIST++ 序列 | 对比视频 |
| :--- | :--- | :--- |
| Jazz Ballet（腾空大跳） | `gJB_sBM_cAll_d09_mJB5_ch07` | [demo1_gJB_sBM_cAll_d09_mJB5_ch07.mp4](assets/videos/demo1_gJB_sBM_cAll_d09_mJB5_ch07.mp4) |
| Middle Hip-hop | `gMH_sBM_cAll_d24_mMH5_ch01` | [demo2_gMH_sBM_cAll_d24_mMH5_ch01.mp4](assets/videos/demo2_gMH_sBM_cAll_d24_mMH5_ch01.mp4) |
| Breakdance（霹雳舞） | `gBR_sBM_cAll_d06_mBR5_ch01` | [demo3_gBR_sBM_cAll_d06_mBR5_ch01.mp4](assets/videos/demo3_gBR_sBM_cAll_d06_mBR5_ch01.mp4) |
| House（浩室舞） | `gHO_sBM_cAll_d21_mHO5_ch08` | [demo4_gHO_sBM_cAll_d21_mHO5_ch08.mp4](assets/videos/demo4_gHO_sBM_cAll_d21_mHO5_ch08.mp4) |
| Krump（狂派舞） | `gKR_sBM_cAll_d30_mKR2_ch07` | [demo5_gKR_sBM_cAll_d30_mKR2_ch07.mp4](assets/videos/demo5_gKR_sBM_cAll_d30_mKR2_ch07.mp4) |

---

## 7. 即插即用快速上手

```bash
pip install -e .
```

### 离线批量滤波（SMPL / SMPL-X 轴角通用）
```python
from minilag_so3 import filter_smpl_sequence

# global_orient: (T, 3), body_pose: (T, 69) SMPL 或 (T, 63) SMPL-X, transl: (T, 3)
go_f, bp_f, tr_f = filter_smpl_sequence(global_orient, body_pose, transl, fps=30.0)
```

### 在线实时流式滤波（0 帧前瞻，支持不规则时间戳）
```python
from minilag_so3 import MiniLagV3SO3, CritDampedVecFilter

pose_filter = MiniLagV3SO3()       # 默认 Opt 档（也可传 min_cutoff/beta_v/beta_a 调节）
root_filter = CritDampedVecFilter()

for R_t, transl_t, timestamp_s in stream:
    R_smooth = pose_filter.step(R_t, timestamp_s)         # (24, 3, 3)
    tr_smooth = root_filter.step(transl_t, timestamp_s)   # (3,)
```

### 复现评测与视频渲染
```bash
# AIST++ 137 序列全量评测与舞蹈 Demo 渲染
python scripts/eval_aistpp_test.py
python scripts/render_demos.py

# 双机 Gemini 336L 实拍评测与叠加视频渲染
python scripts/real_step1_fab_h.py
python scripts/real_step2_eval.py
python scripts/real_step3_render.py
```
