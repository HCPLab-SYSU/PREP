# PREP: 4-Interaction Physical Practice Showcase

This document walks through the frozen four-interaction practice record from [`prep_4interactions_transcript.json`](prep_4interactions_transcript.json) across `I_02`, `square_02`, `Z_02`, and `small_tee_02`. Through these four exchanges, frozen Claude Opus 5.5 calibrates actuator dynamics, rigid-body contact mechanics, and compound-body rotational inertia before switching to goal-image control.

- **English main text** below translates every prompt, physical derivation, predicted trajectory, and outcome feedback turn for international readers.
- **Collapsible `<details>` blocks** under each turn contain the original Chinese messages from the transcript.

### Summary of What the Frozen VLM Learns Across the 4 Interactions

| Exchange | Shape | Key Physical Calibration Discovered / Updated in Context | Step-5 Pusher Err | Step-5 Block Center Err | Step-5 Angle Err |
|---|---|---|---:|---:|---:|
| 1 | `I_02` | Fits 1st-order pusher velocity law ($v_{\text{ss}} \approx 0.725\,a$, $\tau \approx 0.03\text{ s}$) & off-center contact torque ($\Delta\theta \approx -\delta s / (0.005 + s^2)$) | 0.1 px | 1.8 px | 7.2° |
| 2 | `square_02` | Verifies pusher law (<0.05 px error across all 5 steps); calibrates square contact radius & inertia ($\rho^2 \approx 0.0024$) across a +130° push | 0.0 px | 0.7 px | 0.4° |
| 3 | `Z_02` | Tests uniform-density inertia ($\rho^2 \approx 0.00315$) on a compound non-convex shape; **outcome feedback reveals 40.4° over-rotation** | 0.0 px | 19.0 px | 40.4° |
| 4 | `small_tee_02` | **Self-corrects compound-body rotational inertia by $3\times$** ($\rho^2 \approx 0.0095$) from `Z_02` feedback and models concave-notch trapping | 0.1 px | 4.4 px | 7.4° |

---

## Turn 0: World-Model Forecasting Task Instructions

**Prompt**:
> **Task: World Model for a Block-Pushing Scene**
> You are a world model: given the current image, current state, and a sequence of actions, forecast how the scene will evolve after executing those actions.
> - **Scene**: Top-down view. The blue circle is the pusher, the gray object is the block, and a green target decal is painted at the center of the floor (object shape may vary across problems). Coordinates are normalized to `[0, 1]` with the origin `(0, 0)` at the top-left corner (`+x` right, `+y` down).
> - **Actions**: Each primitive action is `[dx, dy]` in chronological order; every 5 primitive actions form 1 merged step (`25` actions = `5` merged steps). Infer how actions drive motion from the true outcomes shown after each problem.
> - **Inputs per problem**: Two historical merged-step frames & poses plus the 10 executed actions between them; current frame, current pose (pusher center, block center, continuous clockwise block angle in degrees), current pusher velocity (normalized units/s), and the next 25 actions.
> - **Required output**: Poses at the end of Merged Steps 1 through 5 as a trailing JSON object (`{"预测": [{"推杆": [x, y], "物块": [x, y, angle_deg]}, ...]}`), without calling any tools. Afterward, you will receive ground-truth poses, per-step errors, and the 5 true outcome frames so you can refine your physical model for subsequent problems. Reply only `收到` to this setup message.

**Assistant**: `收到`

<details>
<summary>Original Chinese Transcript (Turn 0)</summary>

```text
# 任务：推物块场景的世界模型

你是一个世界模型：给定当前画面、当前状态和一串动作，预测执行这串动作后场景会变成什么样。

## 场景
俯视画面。蓝色圆形是推杆，灰色的是物块，地面中央画着一个绿色图案。每一题的物块形状可能不同。

坐标一律是 0 到 1 的归一化值，原点在画面左上角，横坐标向右、纵坐标向下，和图片上看到的方向一致。

## 动作
每个动作是二维的 [横, 纵]，按时间顺序给出，每 5 个动作是一个合并步，25 个动作一共 5 个合并步。动作会产生什么效果，请从每题的真实结果里自己总结。

## 每一题给你的
- 历史：前两个合并步结束时的画面和位姿（更早的在前），以及这期间已经执行的 10 个动作；开局时可能没有历史。
- 当前画面。
- 当前位姿：推杆中心坐标；物块中心坐标；物块角度（度）。物块角度增大时，物块在画面上顺时针转；角度不用取模，转过一整圈就继续往上加或往下减。
- 推杆的当前速度：每秒移动的归一化距离，[横, 纵]。
- 接下来要执行的 25 个动作。

## 你要给的
第 1 到第 5 个合并步结束时的位姿。不要调用任何工具，直接在回答末尾给出一个 JSON：
{"预测": [{"推杆": [横, 纵], "物块": [横, 纵, 角度]}, …共 5 步]}
按步写，第 i 项是第 i 个合并步结束时的位姿。物块的中心和角度沿用题目里给的定义，角度接着当前角度连续地写。

## 之后
之后会一题一题地给你。每题你先作答；作答后会给你这一题的真实结果、你每一步的误差和 5 个合并步结束时的真实画面，请从中总结规律，用到后面的题上。

这一条只要回复「收到」。
```
**Assistant**: `收到`

</details>

---

## Interaction 1: Elongated Bar, `I_02`

### 1. Forecasting Query

<table>
  <tr>
    <td align="center"><img src="problems/I_02/step_m2.png" width="160" alt="Step -2"><br><sub><b>History Step -2</b> (t = -10)</sub></td>
    <td align="center"><img src="problems/I_02/step_m1.png" width="160" alt="Step -1"><br><sub><b>History Step -1</b> (t = -5)</sub></td>
    <td align="center"><img src="problems/I_02/step_0.png" width="160" alt="Step 0"><br><sub><b>Current Step 0</b> (t = 0)</sub></td>
  </tr>
</table>

### 2. Model Physical Reasoning and Forecast

**Pusher dynamics fitted from history**
- The pusher follows a velocity-commanded response with steady-state velocity $v_{\text{ss}} \approx 0.725 \times \text{action}$ and convergence time constant $\tau \approx 0.03\text{ s}$.
- Per-action displacement is approximately $\Delta x \approx 0.0795 \times \text{action} + 0.03 \times (v_{\text{prev}} - 0.725 \times \text{action})$.
- Re-simulating History Merged Step 2 with this formula reproduces the measured pusher coordinates almost exactly. Pusher motion is not blocked by the object.

**Block contact model**
- The block is an elongated bar of normalized length $\approx 0.234$ and width $\approx 0.059$.
- Contact behaves as quasi-static and frictionless.
- Under a perpendicular push $\delta$ at lever arm $s$ from the block center: angular change is $\Delta\theta \approx -\delta \cdot s / (0.005 + s^2)\text{ rad}$, and center-of-mass translation along the push normal is $\Delta c \approx \delta \cdot 0.005 / (0.005 + s^2)$.
- Verified against History Step 2: both rotation and translation match closely.

**Step-by-Step Rollout**
1. **Merged Step 1**: The pusher first pulls back, then pushes the bar rightward near its center with minimal rotation.
2. **Merged Steps 2–4**: The pusher repeatedly pushes the lower end of the bar (which becomes the right end once horizontal by Step 4), rotating the bar counter-clockwise by roughly $30^\circ\text{--}40^\circ$ per merged step.
3. **Merged Step 5**: The pusher moves away from the bar; the block remains stationary.

Effective push depth is discounted slightly to account for minor contact penetration during sustained pushing.

### 3. Ground-Truth Outcome Feedback

<table>
  <tr>
    <td align="center"><img src="problems/I_02/step_1.png" width="135" alt="Step 1"><br><sub><b>Merged Step 1</b> (t = 5)</sub></td>
    <td align="center"><img src="problems/I_02/step_2.png" width="135" alt="Step 2"><br><sub><b>Merged Step 2</b> (t = 10)</sub></td>
    <td align="center"><img src="problems/I_02/step_3.png" width="135" alt="Step 3"><br><sub><b>Merged Step 3</b> (t = 15)</sub></td>
    <td align="center"><img src="problems/I_02/step_4.png" width="135" alt="Step 4"><br><sub><b>Merged Step 4</b> (t = 20)</sub></td>
    <td align="center"><img src="problems/I_02/step_5.png" width="135" alt="Step 5"><br><sub><b>Merged Step 5</b> (t = 25)</sub></td>
  </tr>
</table>

| Merged Step | Predicted Pusher `(x, y)` | True Pusher `(x, y)` | Predicted Block `(x, y, deg)` | True Block `(x, y, deg)` | Pusher Err | Block Center Err | Angle Err |
|---:|---|---|---|---|---:|---:|---:|
| **Step 1** | `(0.6090, 0.3820)` | `(0.6090, 0.3819)` | `(0.6620, 0.3610, 176.5°)` | `(0.6649, 0.3634, 178.3°)` | 0.0 px | 0.8 px | 1.8° |
| **Step 2** | `(0.6630, 0.4580)` | `(0.6632, 0.4576)` | `(0.6930, 0.3520, 146.0°)` | `(0.6991, 0.3533, 144.5°)` | 0.1 px | 1.4 px | 1.5° |
| **Step 3** | `(0.8240, 0.4010)` | `(0.8237, 0.4015)` | `(0.7210, 0.3180, 108.0°)` | `(0.7283, 0.3168, 104.3°)` | 0.1 px | 1.7 px | 3.7° |
| **Step 4** | `(0.8120, 0.3060)` | `(0.8116, 0.3058)` | `(0.7190, 0.2810, 76.0°)` | `(0.7255, 0.2763, 68.8°)` | 0.1 px | 1.8 px | 7.2° |
| **Step 5** | `(0.8310, 0.4280)` | `(0.8306, 0.4284)` | `(0.7190, 0.2810, 76.0°)` | `(0.7255, 0.2763, 68.8°)` | 0.1 px | 1.8 px | 7.2° |

<details>
<summary>Original Chinese Transcript (I_02: Query, Model Output & Feedback)</summary>

**User Query**:
```text
第 1 题。
历史第 1 张画面（当前之前 2 个合并步）：推杆中心（0.4603，0.5037）；物块中心（0.5165，0.3518）；物块角度 154.4 度；推杆速度（0.1443，-0.2833）
[Image: practice_records/problems/I_02/step_m2.png]
历史第 2 张画面（当前之前 1 个合并步）：推杆中心（0.3625，0.3011）；物块中心（0.5165，0.3518）；物块角度 154.4 度；推杆速度（-0.2677，-0.4341）
[Image: practice_records/problems/I_02/step_m1.png]
这期间已经执行的动作：[[-0.6456, 0.2221], [-0.5437, -0.7263], [0.6017, -0.5015], [-0.428, -0.999], [-0.3692, -0.6006], [0.085, -0.2819], [-0.1958, -0.5909], [0.9847, 0.1459], [0.3489, 0.8869], [0.8859, -0.2298]]
当前画面：推杆中心（0.5029，0.2878）；物块中心（0.5543，0.3611）；物块角度 182.0 度；推杆速度（0.6457，-0.1722）
[Image: practice_records/problems/I_02/step_0.png]
接下来要执行的 25 个动作：[[-0.6048, 0.9728], [-0.0363, -0.6046], [0.4838, 0.9713], [0.9499, -0.4499], [0.4105, 0.4958], [-0.3704, 0.6594], [0.1871, -0.1208], [0.8707, 0.6156], [0.2522, -0.706], [-0.5075, 0.5072], [0.8967, -0.8945], [-0.548, 0.6374], [0.604, 0.3305], [0.8077, -0.9389], [0.5471, 0.0289], [-0.6662, -0.6727], [0.4307, -0.3251], [0.5971, 0.783], [-0.7077, -0.8053], [0.0631, -0.2644], [0.5594, 0.8491], [-0.1002, 0.627], [-0.7155, 0.3464], [0.5766, -0.3901], [-0.1376, 0.2514]]
```

**Assistant Forecast**:
```text
**推杆模型（由历史数据拟合）**
- 推杆按速度指令运动，稳态速度约等于 0.725 × 动作，向稳态收敛的时间常数约 0.03 秒。
- 每个动作的位移约为 0.0795 × 动作 + 0.03 ×（上一刻速度 − 0.725 × 动作）。
- 用这个模型复算历史第 2 个合并步，推杆位置几乎完全吻合。推杆运动不受物块阻挡。

**物块模型**
- 物块是一根长条，长约 0.234，宽约 0.059。
- 推的时候是准静态、无摩擦的接触。
- 在偏离中心 s 处垂直推进 δ 时：转角变化约 −δ·s/(0.005+s²) 弧度，中心沿推的方向移动约 δ·0.005/(0.005+s²)。
- 用这个模型复算历史第 2 步，转角和平移量都对得上。

**各步过程**
1. 第 1 步：推杆先后撤，再在接近中心处把条推向右边，转角变化不大。
2. 第 2 至第 4 步：推杆反复推条的下端（第 4 步时条已转平，下端变成右端），条持续逆时针转，每步约转 30 到 40 度。
3. 第 5 步：推杆离开物块，物块不动。

推杆和物块不断接触时会有一点穿透，所以我把实际推动量略微调小了一些。

{"预测": [{"推杆": [0.609, 0.382], "物块": [0.662, 0.361, 176.5]}, {"推杆": [0.663, 0.458], "物块": [0.693, 0.352, 146.0]}, {"推杆": [0.824, 0.401], "物块": [0.721, 0.318, 108.0]}, {"推杆": [0.812, 0.306], "物块": [0.719, 0.281, 76.0]}, {"推杆": [0.831, 0.428], "物块": [0.719, 0.281, 76.0]}]}
```

**Outcome Feedback**:
```text
第 1 题的真实结果：{"预测": [{"推杆": [0.609, 0.3819], "物块": [0.6649, 0.3634, 178.3]}, {"推杆": [0.6632, 0.4576], "物块": [0.6991, 0.3533, 144.5]}, {"推杆": [0.8237, 0.4015], "物块": [0.7283, 0.3168, 104.3]}, {"推杆": [0.8116, 0.3058], "物块": [0.7255, 0.2763, 68.8]}, {"推杆": [0.8306, 0.4284], "物块": [0.7255, 0.2763, 68.8]}]}
每一步的误差（224 像素的画面上，距离单位像素，角度单位度）：第 1 步 推杆 0.0、物块中心 0.8、物块角度 1.8；第 2 步 推杆 0.1、物块中心 1.4、物块角度 1.5；第 3 步 推杆 0.1、物块中心 1.7、物块角度 3.7；第 4 步 推杆 0.1、物块中心 1.8、物块角度 7.2；第 5 步 推杆 0.1、物块中心 1.8、物块角度 7.2
下面依次是第 1 到第 5 个合并步结束时的真实画面。
[Image: practice_records/problems/I_02/step_1.png]
[Image: practice_records/problems/I_02/step_2.png]
[Image: practice_records/problems/I_02/step_3.png]
[Image: practice_records/problems/I_02/step_4.png]
[Image: practice_records/problems/I_02/step_5.png]
这一条只要回复「收到」。
```
**Assistant**: `收到`

</details>

---

## Interaction 2: Square Block, `square_02`

### 1. Forecasting Query

<table>
  <tr>
    <td align="center"><img src="problems/square_02/step_m2.png" width="160" alt="Step -2"><br><sub><b>History Step -2</b> (t = -10)</sub></td>
    <td align="center"><img src="problems/square_02/step_m1.png" width="160" alt="Step -1"><br><sub><b>History Step -1</b> (t = -5)</sub></td>
    <td align="center"><img src="problems/square_02/step_0.png" width="160" alt="Step 0"><br><sub><b>Current Step 0</b> (t = 0)</sub></td>
  </tr>
</table>

### 2. Model Physical Reasoning and Forecast

**Pusher Model**: Reusing the dynamics model verified in Interaction 1 ($v_{\text{ss}} \approx 0.725 \times \text{action}$, $\tau \approx 0.03\text{ s}$, per-step displacement $\approx 0.0795 \times \text{action} + 0.03 \times (v_{\text{prev}} - 0.725 \times \text{action})$).

**Block contact model**: A square block of side length $\approx 0.12$; contact begins when the pusher center is within $\approx 0.089$ of the square center. Modeled as quasi-static frictionless contact with radius-of-gyration squared $\rho^2 = I/m \approx 0.0024$. Validating on History Step 2 predicts angle $232.5^\circ$ and center $(0.4436, 0.4503)$ versus measured $231.7^\circ$ and $(0.4423, 0.4502)$, matching closely.

**Step-by-Step Rollout**
- **Merged Steps 1 & 2**: The pusher maneuvers below-left of the square, passing within $\approx 0.009$ clearance of the left corner without making contact; the square stays completely still.
- **Merged Step 3**: At primitive action 14, the pusher contacts the lower-left edge near the leftmost corner ($\approx 0.053$ offset from edge midpoint). Action 15 drives strongly upper-right ($\approx 0.08$), rotating the square clockwise by $\approx 42^\circ$ while translating it upper-right.
- **Merged Step 4**: Action 16 continues pushing the upper half of that edge for another $\approx 31^\circ$ clockwise rotation before sliding past the corner at action 17 and breaking contact.
- **Merged Step 5**: At the end of action 21, the pusher contacts the upper-left edge near the corner; actions 22–23 push lower-right, adding another $\approx 54^\circ$ clockwise rotation and translating the square lower-right before departing upward.

### 3. Ground-Truth Outcome Feedback

<table>
  <tr>
    <td align="center"><img src="problems/square_02/step_1.png" width="135" alt="Step 1"><br><sub><b>Merged Step 1</b> (t = 5)</sub></td>
    <td align="center"><img src="problems/square_02/step_2.png" width="135" alt="Step 2"><br><sub><b>Merged Step 2</b> (t = 10)</sub></td>
    <td align="center"><img src="problems/square_02/step_3.png" width="135" alt="Step 3"><br><sub><b>Merged Step 3</b> (t = 15)</sub></td>
    <td align="center"><img src="problems/square_02/step_4.png" width="135" alt="Step 4"><br><sub><b>Merged Step 4</b> (t = 20)</sub></td>
    <td align="center"><img src="problems/square_02/step_5.png" width="135" alt="Step 5"><br><sub><b>Merged Step 5</b> (t = 25)</sub></td>
  </tr>
</table>

| Merged Step | Predicted Pusher `(x, y)` | True Pusher `(x, y)` | Predicted Block `(x, y, deg)` | True Block `(x, y, deg)` | Pusher Err | Block Center Err | Angle Err |
|---:|---|---|---|---|---:|---:|---:|
| **Step 1** | `(0.3824, 0.6445)` | `(0.3823, 0.6445)` | `(0.4423, 0.4502, 231.7°)` | `(0.4423, 0.4502, 231.7°)` | 0.0 px | 0.0 px | 0.0° |
| **Step 2** | `(0.3020, 0.5137)` | `(0.3020, 0.5138)` | `(0.4423, 0.4502, 231.7°)` | `(0.4423, 0.4502, 231.7°)` | 0.0 px | 0.0 px | 0.0° |
| **Step 3** | `(0.4025, 0.4058)` | `(0.4025, 0.4059)` | `(0.4886, 0.4361, 274.9°)` | `(0.4860, 0.4370, 273.3°)` | 0.0 px | 0.6 px | 1.6° |
| **Step 4** | `(0.4476, 0.3368)` | `(0.4474, 0.3369)` | `(0.5263, 0.4478, 307.1°)` | `(0.5262, 0.4494, 307.8°)` | 0.0 px | 0.4 px | 0.7° |
| **Step 5** | `(0.5784, 0.3648)` | `(0.5784, 0.3649)` | `(0.5535, 0.5076, 361.6°)` | `(0.5507, 0.5085, 362.0°)` | 0.0 px | 0.7 px | 0.4° |

<details>
<summary>Original Chinese Transcript (square_02: Query, Model Output & Feedback)</summary>

**User Query**:
```text
第 2 题。
历史第 1 张画面（当前之前 2 个合并步）：推杆中心（0.2956，0.3269）；物块中心（0.4113，0.4670）；物块角度 245.5 度；推杆速度（0.6189，-0.2747）
[Image: practice_records/problems/square_02/step_m2.png]
历史第 2 张画面（当前之前 1 个合并步）：推杆中心（0.3008，0.4899）；物块中心（0.4113，0.4670）；物块角度 245.5 度；推杆速度（0.5562，-0.0970）
[Image: practice_records/problems/square_02/step_m1.png]
这期间已经执行的动作：[[-0.4074, 0.4394], [-0.3818, 0.9437], [0.3577, 0.5829], [-0.286, 0.2821], [0.7593, -0.1309], [0.2641, 0.2558], [0.8529, 0.3086], [-0.6653, 0.5938], [-0.198, 0.174], [0.1974, 0.2883]]
当前画面：推杆中心（0.3488，0.6095）；物块中心（0.4423，0.4502）；物块角度 231.7 度；推杆速度（0.1452，0.2099）
[Image: practice_records/problems/square_02/step_0.png]
接下来要执行的 25 个动作：[[-0.5215, 0.184], [0.1871, 0.0974], [0.7899, 0.0482], [-0.5013, 0.0232], [0.5694, 0.011], [-0.4533, 0.0052], [-0.6231, 0.0024], [-0.3877, -0.9943], [-0.0049, -0.282], [0.4157, -0.5208], [-0.0727, -0.5768], [0.2812, -0.48], [-0.11, 0.958], [0.3601, -0.5691], [0.9507, -0.7527], [0.9978, -0.5313], [-0.4185, -0.5417], [0.2219, -0.317], [-0.7728, 0.3632], [0.3846, 0.4997], [0.5898, 0.0164], [0.8591, 0.8552], [0.3247, 0.0793], [-0.0126, -0.5555], [-0.3026, -0.2455]]
```

**Assistant Forecast**:
```text
**推杆**：沿用第 1 题验证过的模型，即速度约 0.725×动作，收敛时间常数约 0.03 秒，每个动作的位移约 0.0795×动作 + 0.03×(上一速度 − 0.725×动作)。

**物块**：这次是正方形，边长约 0.12。推杆中心离正方形中心 0.089 时开始接触。被推时按准静态、无摩擦处理，转动惯量对质量之比 ρ² ≈ 0.0024。用历史第 2 步检验：模型算出角度 232.5、中心 (0.4436, 0.4503)，实际是 231.7 和 (0.4423, 0.4502)，基本吻合。

**各合并步推演：**
- **第 1、2 步**：推杆在正方形左下方绕行，最近时离左角还有约 0.009 的空隙，没碰到，物块不动。
- **第 3 步**：第 14 个动作末，推杆碰到左下那条边，接触点靠近最左的角，偏离边中点约 0.053。第 15 个动作向右上猛推约 0.08，正方形顺时针转约 42°，并被推向右上。
- **第 4 步**：第 16 个动作继续推这条边的上半部分，又转约 31°。第 17 个动作推杆滑过角离开。之后推杆不再碰到物块。
- **第 5 步**：第 21 个动作末，推杆碰到左上那条边，接触点也靠近角。第 22、23 个动作向右下推，又顺时针转约 54°，正方形被推向右下。之后推杆向上离开。

{"预测": [{"推杆": [0.3824, 0.6445], "物块": [0.4423, 0.4502, 231.7]}, {"推杆": [0.3020, 0.5137], "物块": [0.4423, 0.4502, 231.7]}, {"推杆": [0.4025, 0.4058], "物块": [0.4886, 0.4361, 274.9]}, {"推杆": [0.4476, 0.3368], "物块": [0.5263, 0.4478, 307.1]}, {"推杆": [0.5784, 0.3648], "物块": [0.5535, 0.5076, 361.6]}]}
```

**Outcome Feedback**:
```text
第 2 题的真实结果：{"预测": [{"推杆": [0.3823, 0.6445], "物块": [0.4423, 0.4502, 231.7]}, {"推杆": [0.302, 0.5138], "物块": [0.4423, 0.4502, 231.7]}, {"推杆": [0.4025, 0.4059], "物块": [0.486, 0.437, 273.3]}, {"推杆": [0.4474, 0.3369], "物块": [0.5262, 0.4494, 307.8]}, {"推杆": [0.5784, 0.3649], "物块": [0.5507, 0.5085, 362.0]}]}
每一步的误差（224 像素的画面上，距离单位像素，角度单位度）：第 1 步 推杆 0.0、物块中心 0.0、物块角度 0.0；第 2 步 推杆 0.0、物块中心 0.0、物块角度 0.0；第 3 步 推杆 0.0、物块中心 0.6、物块角度 1.6；第 4 步 推杆 0.0、物块中心 0.4、物块角度 0.7；第 5 步 推杆 0.0、物块中心 0.7、物块角度 0.4
下面依次是第 1 到第 5 个合并步结束时的真实画面。
[Image: practice_records/problems/square_02/step_1.png]
[Image: practice_records/problems/square_02/step_2.png]
[Image: practice_records/problems/square_02/step_3.png]
[Image: practice_records/problems/square_02/step_4.png]
[Image: practice_records/problems/square_02/step_5.png]
这一条只要回复「收到」。
```
**Assistant**: `收到`

</details>

---

## Interaction 3: Non-Convex Z Block, `Z_02`

### 1. Forecasting Query

<table>
  <tr>
    <td align="center"><img src="problems/Z_02/step_m2.png" width="160" alt="Step -2"><br><sub><b>History Step -2</b> (t = -10)</sub></td>
    <td align="center"><img src="problems/Z_02/step_m1.png" width="160" alt="Step -1"><br><sub><b>History Step -1</b> (t = -5)</sub></td>
    <td align="center"><img src="problems/Z_02/step_0.png" width="160" alt="Step 0"><br><sub><b>Current Step 0</b> (t = 0)</sub></td>
  </tr>
</table>

### 2. Model Physical Reasoning and Forecast

**Block geometry**: Composed of two $2 \times 1$ bars offset by one grid cell (cell width $\approx 0.0586$, pusher radius $\approx 0.0293$). Assuming uniform mass density gives $\rho^2 = I/m \approx 0.00315$. Reusing the pusher model and quasi-static frictionless contact law from Interactions 1–2.

**Step-by-Step Rollout**
- **Merged Step 1**:
  - The pusher starts tucked inside the concave notch on the left of the lower bar, flush against the underside of the upper-left arm.
  - Action 1 pushes upper-right into the notch against both edges, lifting the left arm and rotating the Z-block clockwise by $\approx 33^\circ$.
  - Actions 2–3 stay lodged in the notch, translating the block lower-right with little rotation.
  - Actions 4–5 slide out of the notch while pushing the underside of the upper-left arm, rotating another $\approx 34^\circ$ to $\approx 112.9^\circ$.
- **Merged Step 2**: The pusher retreats; action 8 grazes the upper-left convex corner from above, causing a small counter-clockwise rotation ($\approx 3.7^\circ$) and slight downward shift.
- **Merged Step 3**: The pusher moves in free space below-left of the block without contact; the block remains stationary.
- **Merged Step 4**: Action 18 strikes the tip corner of the upper-left arm from below and action 19 continues pushing along that edge, rotating clockwise by another $\approx 39^\circ$ with a slight lower-right shift before disengaging at action 20.
- **Merged Step 5**: The pusher stays upper-right far from the block; no contact occurs.

### 3. Ground-Truth Outcome Feedback

<table>
  <tr>
    <td align="center"><img src="problems/Z_02/step_1.png" width="135" alt="Step 1"><br><sub><b>Merged Step 1</b> (t = 5)</sub></td>
    <td align="center"><img src="problems/Z_02/step_2.png" width="135" alt="Step 2"><br><sub><b>Merged Step 2</b> (t = 10)</sub></td>
    <td align="center"><img src="problems/Z_02/step_3.png" width="135" alt="Step 3"><br><sub><b>Merged Step 3</b> (t = 15)</sub></td>
    <td align="center"><img src="problems/Z_02/step_4.png" width="135" alt="Step 4"><br><sub><b>Merged Step 4</b> (t = 20)</sub></td>
    <td align="center"><img src="problems/Z_02/step_5.png" width="135" alt="Step 5"><br><sub><b>Merged Step 5</b> (t = 25)</sub></td>
  </tr>
</table>

| Merged Step | Predicted Pusher `(x, y)` | True Pusher `(x, y)` | Predicted Block `(x, y, deg)` | True Block `(x, y, deg)` | Pusher Err | Block Center Err | Angle Err |
|---:|---|---|---|---|---:|---:|---:|
| **Step 1** | `(0.7283, 0.6357)` | `(0.7283, 0.6356)` | `(0.7292, 0.7086, 112.9°)` | `(0.7704, 0.6836, 75.8°)` | 0.0 px | 10.8 px | 37.1° |
| **Step 2** | `(0.6681, 0.6426)` | `(0.6679, 0.6425)` | `(0.7301, 0.7143, 109.2°)` | `(0.7713, 0.6846, 75.7°)` | 0.0 px | 11.4 px | 33.5° |
| **Step 3** | `(0.6182, 0.6576)` | `(0.6182, 0.6575)` | `(0.7301, 0.7143, 109.2°)` | `(0.7713, 0.6846, 75.7°)` | 0.0 px | 11.4 px | 33.5° |
| **Step 4** | `(0.8303, 0.6181)` | `(0.8303, 0.6180)` | `(0.7473, 0.7318, 147.9°)` | `(0.8375, 0.7203, 106.5°)` | 0.0 px | 20.4 px | 41.4° |
| **Step 5** | `(0.7830, 0.5716)` | `(0.7829, 0.5715)` | `(0.7473, 0.7318, 147.9°)` | `(0.8315, 0.7399, 107.5°)` | 0.0 px | 19.0 px | 40.4° |

<details>
<summary>Original Chinese Transcript (Z_02: Query, Model Output & Feedback)</summary>

**User Query**:
```text
第 3 题。
历史第 1 张画面（当前之前 2 个合并步）：推杆中心（0.3809，0.6613）；物块中心（0.5375，0.6587）；物块角度 55.6 度；推杆速度（0.4794，-0.4607）
[Image: practice_records/problems/Z_02/step_m2.png]
历史第 2 张画面（当前之前 1 个合并步）：推杆中心（0.5234，0.7925）；物块中心（0.5478，0.6626）；物块角度 52.3 度；推杆速度（0.3652，0.3570）
[Image: practice_records/problems/Z_02/step_m1.png]
这期间已经执行的动作：[[0.9031, 0.1911], [-0.539, 0.3923], [0.7041, 0.7927], [0.1812, 0.0916], [0.501, 0.4891], [0.0887, -0.7536], [-0.3912, -0.5279], [-0.2038, -0.5879], [-0.025, -0.7131], [0.3494, 0.1167]]
当前画面：推杆中心（0.5122，0.6045）；物块中心（0.5844，0.6233）；物块角度 41.1 度；推杆速度（0.2554，0.0887）
[Image: practice_records/problems/Z_02/step_0.png]
接下来要执行的 25 个动作：[[0.9754, -0.7752], [0.1958, 0.718], [0.6701, 0.6804], [0.6959, -0.3575], [0.1171, 0.1278], [-0.4449, -0.7541], [0.0457, 0.8093], [-0.6247, -0.1335], [-0.4454, 0.3248], [0.9349, -0.2683], [-0.085, -0.6519], [-0.4109, 0.814], [-0.4189, -0.186], [0.2284, 0.1972], [-0.27, 0.1213], [0.3402, -0.6059], [0.9244, -0.4829], [0.8532, 0.9844], [0.6513, 0.0682], [-0.0373, -0.6779], [0.6132, -0.085], [-0.0908, 0.5123], [-0.1239, -0.4474], [-0.4145, -0.2129], [-0.7825, -0.2289]]
```

**Assistant Forecast**:
```text
**物块形状**：Z 字形四连块，由两根 2×1 的条错开一格组成，单格边长约 0.0586。按均匀密度算，转动惯量对质量之比约 0.00315。推杆半径约 0.0293。推杆模型和准静态、无摩擦的接触模型沿用前两题。

**第 1 步（物块大幅顺时针转）**：
- 推杆一开始就在下条左侧的凹角里，紧贴上条左臂的下沿。
- 第 1 个动作往右上推，推杆卡进凹角，同时顶住两条边，左臂被顶起，物块顺时针转约 33°。
- 第 2、3 个动作中推杆仍卡在凹角，带着物块向右下平移，转动很小。
- 第 4、5 个动作推杆滑出凹角，只顶上条左臂下沿，又转约 34°。
- 本步结束时角度约 112.9°。

**第 2 步**：推杆后撤，第 8 个动作从上方擦过物块左上的凸角，物块小幅逆时针转约 3.7°，略微下移。第 10 个动作末只是刚好碰到那个角。

**第 3 步**：推杆在物块左下方活动，碰不到物块，物块不动。

**第 4 步**：第 18 个动作推杆从下方顶到上条左臂的末端角，接着第 19 个动作沿这条下沿继续顶，物块又顺时针转约 39°，并略向右下移动。第 20 个动作推杆离开。

**第 5 步**：推杆在物块右上方，离物块较远，物块不动。

{"预测": [{"推杆": [0.7283, 0.6357], "物块": [0.7292, 0.7086, 112.9]}, {"推杆": [0.6681, 0.6426], "物块": [0.7301, 0.7143, 109.2]}, {"推杆": [0.6182, 0.6576], "物块": [0.7301, 0.7143, 109.2]}, {"推杆": [0.8303, 0.6181], "物块": [0.7473, 0.7318, 147.9]}, {"推杆": [0.7830, 0.5716], "物块": [0.7473, 0.7318, 147.9]}]}
```

**Outcome Feedback**:
```text
第 3 题的真实结果：{"预测": [{"推杆": [0.7283, 0.6356], "物块": [0.7704, 0.6836, 75.8]}, {"推杆": [0.6679, 0.6425], "物块": [0.7713, 0.6846, 75.7]}, {"推杆": [0.6182, 0.6575], "物块": [0.7713, 0.6846, 75.7]}, {"推杆": [0.8303, 0.618], "物块": [0.8375, 0.7203, 106.5]}, {"推杆": [0.7829, 0.5715], "物块": [0.8315, 0.7399, 107.5]}]}
每一步的误差（224 像素的画面上，距离单位像素，角度单位度）：第 1 步 推杆 0.0、物块中心 10.8、物块角度 37.1；第 2 步 推杆 0.0、物块中心 11.4、物块角度 33.5；第 3 步 推杆 0.0、物块中心 11.4、物块角度 33.5；第 4 步 推杆 0.0、物块中心 20.4、物块角度 41.4；第 5 步 推杆 0.0、物块中心 19.0、物块角度 40.4
下面依次是第 1 到第 5 个合并步结束时的真实画面。
[Image: practice_records/problems/Z_02/step_1.png]
[Image: practice_records/problems/Z_02/step_2.png]
[Image: practice_records/problems/Z_02/step_3.png]
[Image: practice_records/problems/Z_02/step_4.png]
[Image: practice_records/problems/Z_02/step_5.png]
这一条只要回复「收到」。
```
**Assistant**: `收到`

</details>

---

## Interaction 4: Small T Block, `small_tee_02`

### 1. Forecasting Query

<table>
  <tr>
    <td align="center"><img src="problems/small_tee_02/step_m2.png" width="160" alt="Step -2"><br><sub><b>History Step -2</b> (t = -10)</sub></td>
    <td align="center"><img src="problems/small_tee_02/step_m1.png" width="160" alt="Step -1"><br><sub><b>History Step -1</b> (t = -5)</sub></td>
    <td align="center"><img src="problems/small_tee_02/step_0.png" width="160" alt="Step 0"><br><sub><b>Current Step 0</b> (t = 0)</sub></td>
  </tr>
</table>

### 2. Model Physical Reasoning and Forecast

**Block geometry and inertia update**: A T-tetromino with a $3 \times 1$ crossbar and a $1 \times 1$ stem protruding from the middle cell (grid unit $\approx 0.0586$).
- From the rendered frames, the reported block center lies at the junction between the crossbar and the protruding stem (the midpoint of the crossbar's inner edge), which serves as the center of rotation.
- **Crucial update from Interaction 3's error feedback**: The ground-truth outcome on the `Z` shape revealed that the simulator's effective rotational inertia for multi-part shapes is substantially larger than uniform-density estimates. Adjusting $\rho^2 = I/m \approx 0.0095$ (roughly $3\times$ that of a uniform T-tetromino), while keeping the verified pusher dynamics model.

**Step-by-Step Rollout**
- **Merged Step 1**: Action 1 pulls away after a light touch on the left end face; action 3 strikes the top-left corner from upper-left (rotating counter-clockwise); action 4 slides along the top edge into the concave notch between crossbar and stem; actions 4–5 carry the block lower-right while slowly rotating counter-clockwise to $\approx 168^\circ$.
- **Merged Step 2**: Action 6 nudges the left face of the stem (slight clockwise rotation), then action 8 slides left past the top-left corner and presses the left end downward (net slight counter-clockwise rotation).
- **Merged Step 3**: Actions 12–13 push longitudinally against the left end face of the crossbar, translating the block upper-right while rotating counter-clockwise by $\approx 9^\circ$.
- **Merged Step 4**: Action 18 slides onto the top edge; action 19 locks back into the concave notch and pushes the block rightward by $\approx 0.055$; action 20 presses the left crossbar segment downward for $\approx 13^\circ$ counter-clockwise rotation.
- **Merged Step 5**: Action 21 gives one final press on the left end before moving away into free space.

### 3. Ground-Truth Outcome Feedback

<table>
  <tr>
    <td align="center"><img src="problems/small_tee_02/step_1.png" width="135" alt="Step 1"><br><sub><b>Merged Step 1</b> (t = 5)</sub></td>
    <td align="center"><img src="problems/small_tee_02/step_2.png" width="135" alt="Step 2"><br><sub><b>Merged Step 2</b> (t = 10)</sub></td>
    <td align="center"><img src="problems/small_tee_02/step_3.png" width="135" alt="Step 3"><br><sub><b>Merged Step 3</b> (t = 15)</sub></td>
    <td align="center"><img src="problems/small_tee_02/step_4.png" width="135" alt="Step 4"><br><sub><b>Merged Step 4</b> (t = 20)</sub></td>
    <td align="center"><img src="problems/small_tee_02/step_5.png" width="135" alt="Step 5"><br><sub><b>Merged Step 5</b> (t = 25)</sub></td>
  </tr>
</table>

| Merged Step | Predicted Pusher `(x, y)` | True Pusher `(x, y)` | Predicted Block `(x, y, deg)` | True Block `(x, y, deg)` | Pusher Err | Block Center Err | Angle Err |
|---:|---|---|---|---|---:|---:|---:|
| **Step 1** | `(0.4282, 0.5520)` | `(0.4280, 0.5522)` | `(0.4918, 0.5692, 168.3°)` | `(0.4868, 0.5721, 172.3°)` | 0.1 px | 1.3 px | 4.0° |
| **Step 2** | `(0.3492, 0.6318)` | `(0.3490, 0.6321)` | `(0.5166, 0.5806, 165.7°)` | `(0.5139, 0.5893, 169.0°)` | 0.1 px | 2.1 px | 3.3° |
| **Step 3** | `(0.4301, 0.6479)` | `(0.4298, 0.6481)` | `(0.5660, 0.5641, 156.8°)` | `(0.5730, 0.5733, 161.2°)` | 0.1 px | 2.6 px | 4.4° |
| **Step 4** | `(0.5742, 0.6244)` | `(0.5740, 0.6244)` | `(0.6515, 0.5999, 141.0°)` | `(0.6486, 0.6136, 150.9°)` | 0.0 px | 3.1 px | 9.9° |
| **Step 5** | `(0.6445, 0.7704)` | `(0.6442, 0.7705)` | `(0.6559, 0.6051, 137.6°)` | `(0.6579, 0.6248, 145.0°)` | 0.1 px | 4.4 px | 7.4° |

<details>
<summary>Original Chinese Transcript (small_tee_02: Query, Model Output & Feedback)</summary>

**User Query**:
```text
第 4 题。
历史第 1 张画面（当前之前 2 个合并步）：推杆中心（0.5698，0.6390）；物块中心（0.4112，0.4748）；物块角度 197.6 度；推杆速度（0.0859，-0.4711）
[Image: practice_records/problems/small_tee_02/step_m2.png]
历史第 2 张画面（当前之前 1 个合并步）：推杆中心（0.3464，0.6049）；物块中心（0.4112，0.4748）；物块角度 197.6 度；推杆速度（-0.6401，-0.3405）
[Image: practice_records/problems/small_tee_02/step_m1.png]
这期间已经执行的动作：[[0.0968, -0.2845], [-0.7103, -0.1102], [-0.8965, 0.3767], [-0.6919, 0.103], [-0.8804, -0.4653], [0.141, -0.2665], [-0.703, -0.5407], [-0.0238, 0.8808], [-0.3478, -0.9763], [0.6589, -0.8651]]
当前画面：推杆中心（0.2912，0.4729）；物块中心（0.4112，0.4748）；物块角度 197.6 度；推杆速度（0.4832，-0.6275）
[Image: practice_records/problems/small_tee_02/step_0.png]
接下来要执行的 25 个动作：[[-0.4766, -0.6178], [0.3522, 0.1068], [0.6854, 0.7494], [0.4132, 0.5453], [0.7797, 0.6156], [0.0524, -0.6009], [-0.1193, 0.5767], [-0.6142, 0.3813], [-0.3808, 0.9815], [-0.1995, -0.6914], [0.9415, 0.4977], [0.461, -0.4658], [0.2845, 0.419], [-0.3944, 0.4318], [-0.3043, -0.6764], [-0.1699, -0.9437], [0.3471, 0.4356], [0.7955, -0.3682], [0.9951, 0.0811], [-0.0994, 0.9396], [-0.4723, 0.702], [0.9109, 0.7041], [0.8551, -0.0393], [0.2817, 0.5822], [-0.9137, -0.5077]]
```

**Assistant Forecast**:
```text
**物块形状**：T 形四连块，横条长 3 格、粗 1 格，横条中间凸出 1 格。单格边长约 0.0586。

- 从画面判断，题目给的物块中心在横条和凸出那格的交界处，也就是横条内侧边的中点。我把它当作转动中心。
- 上一题 Z 形的真实结果显示，物块的实际转动惯量比均匀密度算出来的大很多。所以这里取转动惯量对质量之比约 0.0095，大约是均匀 T 形的 3 倍。
- 推杆模型沿用前几题，前几题位置基本都对上了。

**第 1 步**：
- 推杆一开始贴着横条的左端面，第 1 个动作就离开了，只轻碰一下。
- 第 3 个动作从左上方撞到横条左上角，把左端往下压，物块逆时针转。
- 第 4 个动作推杆顺着横条上沿滑向凸出格，卡进两者之间的凹角。
- 第 4、5 个动作推杆卡在凹角里，带着物块向右下平移，物块边走边慢慢逆时针转。
- 本步结束时约 168°。

**第 2 步**：第 6 个动作推杆顶凸出格的左侧面，物块略微顺时针转。第 8 个动作推杆沿横条上沿往左滑过左上角，把左端往下压，物块再逆时针转一些。

**第 3 步**：第 12、13 个动作推杆从左边沿长度方向顶横条的左端面，物块被推向右上，同时逆时针转约 9°。

**第 4 步**：
- 第 18 个动作推杆从左上角滑上横条上沿。
- 第 19 个动作推杆再次卡进凹角，把物块向右推了约 0.055。
- 第 20 个动作推杆往下压横条左段，物块逆时针转约 13°。

**第 5 步**：第 21 个动作推杆在左端又压了一下后离开，之后不再接触物块。

{"预测": [{"推杆": [0.4282, 0.5520], "物块": [0.4918, 0.5692, 168.3]}, {"推杆": [0.3492, 0.6318], "物块": [0.5166, 0.5806, 165.7]}, {"推杆": [0.4301, 0.6479], "物块": [0.5660, 0.5641, 156.8]}, {"推杆": [0.5742, 0.6244], "物块": [0.6515, 0.5999, 141.0]}, {"推杆": [0.6445, 0.7704], "物块": [0.6559, 0.6051, 137.6]}]}
```

**Outcome Feedback**:
```text
第 4 题的真实结果：{"预测": [{"推杆": [0.428, 0.5522], "物块": [0.4868, 0.5721, 172.3]}, {"推杆": [0.349, 0.6321], "物块": [0.5139, 0.5893, 169.0]}, {"推杆": [0.4298, 0.6481], "物块": [0.573, 0.5733, 161.2]}, {"推杆": [0.574, 0.6244], "物块": [0.6486, 0.6136, 150.9]}, {"推杆": [0.6442, 0.7705], "物块": [0.6579, 0.6248, 145.0]}]}
每一步的误差（224 像素的画面上，距离单位像素，角度单位度）：第 1 步 推杆 0.1、物块中心 1.3、物块角度 4.0；第 2 步 推杆 0.1、物块中心 2.1、物块角度 3.3；第 3 步 推杆 0.1、物块中心 2.6、物块角度 4.4；第 4 步 推杆 0.0、物块中心 3.1、物块角度 9.9；第 5 步 推杆 0.1、物块中心 4.4、物块角度 7.4
下面依次是第 1 到第 5 个合并步结束时的真实画面。
[Image: practice_records/problems/small_tee_02/step_1.png]
[Image: practice_records/problems/small_tee_02/step_2.png]
[Image: practice_records/problems/small_tee_02/step_3.png]
[Image: practice_records/problems/small_tee_02/step_4.png]
[Image: practice_records/problems/small_tee_02/step_5.png]
这一条只要回复「收到」。
```
**Assistant**: `收到`

</details>

---

## Frozen Prefix Turn 5: Transition from Forecasting to Visual Goal-Image Control

After the four forecasting exchanges, a single transition message switches the frozen prefix to goal-image control. The resulting prefix is cached and reused unchanged across all 350 evaluation episodes, including unseen shapes `L`, `T`, and `+`:

**Prompt**:
> **Task Switch: Direct Visual Block-Pushing Control**
> We are switching tasks: instead of forecasting future states, you now control the pusher to move and orient the block to match the **goal image**.
> - **Inputs per control round**: Up to two historical merged-step frames (oldest first) and the 10 actions executed between them (omitted on Round 1); the current frame; and the goal image. **Only images and past actions are provided, with no numerical coordinates or velocities.**
> - **Required output**: Write the next `25` primitive actions (`5` merged steps), each `[dx, dy]` in `[-1, 1]`, directly as a trailing JSON object `{"动作": [[dx, dy], ...]}` without calling any tools. Reply only `收到` to freeze this transition.

**Assistant**: `收到`

<details>
<summary>Verbatim Original Chinese Task-Transition Turn</summary>

```text
接下来换一种题：不再预测，改成由你控制推杆，把物块推到目标画面里的位置和朝向。

## 每一题给你的
- 历史：当前之前最多两个合并步结束时的画面（更早的在前），以及这期间已经执行的动作；开局时没有历史。
- 当前画面。
- 目标画面：要达到的样子。
只有画面，没有坐标和速度的数值。

## 你要给的
接下来要执行的 25 个动作。动作和前面题目里的动作是同一种：每个动作是二维的 [横, 纵]，取值在 -1 到 1 之间，按时间顺序一步一步执行，每 5 个动作是一个合并步。
不要调用任何工具，直接在回答末尾给出一个 JSON：
{"动作": [[横, 纵], …共 25 个]}

这一条只要回复「收到」。
```
**Assistant**: `收到`

</details>
