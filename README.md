# coastal_salt — 沿海水务抽灌方案盐楔评估系统

面向沿海水务部门的**抽灌（pump-and-recharge）方案评估** Python 包。给定一个
二维垂向剖面方案（海岸→内陆 300×900 网格），系统输出三项核心预测：

1. **盐楔位置** —— 盐楔 toe（咸淡水界面陆侧端点）坐标、逐列界面深度、楔长与
   咸水当量体积；
2. **浓度分布** —— 完整 `(nz=300, nx=900)` 盐浓度场（`kg/m³`）与等效淡水水头场，
   可通过作业接口下载 `.npy`；
3. **井口出水盐度** —— 每口抽水井按屏幕段实际取水浓度加权的 flow-weighted
   出水盐度（`kg/m³` 与 `g/L`），以及累计采盐量/采水量。

系统内置**质量账本（ledger）**，保证每 1 kg 盐的变化都可追溯到面通量或井源；
对任务明确要求的四类情形（封闭边界、密度差趋零、井流量符号切换、抽灌同刻）
提供守恒检查；并对**泵站遥测暂时缺失**给出显式策略，绝不在数据丢失时凭空删除
盐质量。

> 验收结论（本机实测，2026-12-11 最终代码树复跑，`bash scripts/verify.sh` 退出码 0）：
>
> | 硬约束 | 要求 | 实测 | 结论 |
> |---|---|---|---|
> | 300×900 峰值内存 | ≤ 520 MiB | **101.4 / 101.4 MiB**（verify 与 benchmark 两个子进程探针；同日各次复跑区间 101.1–101.9） | ✅ 余量 ~5 倍 |
> | 交互提交 HTTP p99 | < 65 ms | **1.33 ms**（verify, n=80）/ **1.36 ms**（benchmark, n=100；同日早前复跑 1.11 / 1.59 ms） | ✅ 余量 ~45 倍 |
> | 四项守恒检查 | 全部通过 | 闭合相对误差 **≤ 1.8e-16**（机器精度） | ✅ |
> | 缺失遥测 hold-last | 与完整数据一致 | 全场最大误差 **0.0**（位级一致） | ✅ |
> | 自动化测试 | — | **62 passed**（pytest，38.5 s；早前一次 31.8 s） | ✅ |

完整证据见 [`reports/verification_report.json`](reports/verification_report.json)
与 [`reports/benchmark.json`](reports/benchmark.json)。

---

## 1. 快速开始

环境：Python ≥ 3.10，仅依赖 `numpy>=1.24`；`scipy` 为可选求解回退（不安装也能
跑通全部验收）；测试需要 `pytest`。

```bash
# 在仓库根目录 /workspace 下（本机依赖装在用户 site-packages，不要用 -I）
python3 -m coastal_salt.verify            # 七项验收：5 个守恒/遥测检查 + 内存 + HTTP p99
python3 -m coastal_salt.verify --quick    # 只跑五个场景检查（数秒，不写报告）
python3 -m coastal_salt.benchmark         # 延迟/内存/300x900 评估计时，写 reports/benchmark.json
python3 -m pytest                         # 62 个测试（含标记 slow 的 300x900 内存闸门）
python3 -m pytest -m "not slow"           # 仅快速单元/场景测试
bash scripts/verify.sh                    # 一键：verify + benchmark + pytest（约 2 分钟）
```

命令行：

```bash
python3 -m coastal_salt demo                       # 内置 120 天标准 300x900 方案（约 60 s）
python3 -m coastal_salt demo --profile interactive --days 60
python3 -m coastal_salt run my_scheme.json --out outputs/   # 评估 JSON 方案并落盘报告/场
python3 -m coastal_salt server --host 0.0.0.0 --port 8000 --workers 2
```

若执行过 `pip install -e . --no-deps`，还会得到控制台脚本 `coastal-salt`
（等价于 `python3 -m coastal_salt.cli`）。

HTTP 最小流程（先启动 `python3 -m coastal_salt.server --port 8000`）：

```bash
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/api/v1/examples/interactive

# 把内置交互方案导出为 JSON 文件，再作为提交体（/submit 只做解析+校验+入队）
python3 - <<'PY'
import json
from coastal_salt.examples_scheme import interactive_payload
with open("/tmp/interactive.json", "w", encoding="utf-8") as f:
    json.dump(interactive_payload(), f)
PY
curl -s -X POST http://127.0.0.1:8000/api/v1/submit \
     -H 'Content-Type: application/json' \
     --data @/tmp/interactive.json
curl -s http://127.0.0.1:8000/api/v1/jobs/<job_id>
curl -OJ "http://127.0.0.1:8000/api/v1/jobs/<job_id>/field.npy?name=concentration"
```

---

## 2. 网格与坐标约定

- 浓度数组固定为 `C[j, i]`：**轴 0 是垂向 `z`（j=0 为底部，向上），长度 `nz=300`，
  `dz=2 m`（含水层厚 600 m）；轴 1 是海岸→内陆 `x`，长度 `nx=900`，`dx=10 m`
  （域长 9000 m）**。因此任务网格的字面形状就是 `C.shape == (300, 900)`。
- 所有二维量均按**单位 out-of-plane 宽度（1 m 堤线长度）**计；单元格体
  `V = dx·dz = 20 m²`（每米宽度），盐质量 `M = Σ φ C V`，单位 kg/m。
- 解析器同时容忍常见异名：`nz/rows/ny`、`nx/cols`、`shape/grid_shape`、
  `phi/porosity`、`rate/q/flow/Q`、边界侧别名 `west/coast/sea`、
  `east/inland`、`base/bed`、`surface` 等；也接受 x-first 的
  `{"nx":300,"ny":900}`（此时数组形状为 `(900,300)`，并在文档中明确标注转置约定）。

```python
from coastal_salt import Grid
g = Grid.task_300x900()
assert g.shape == (300, 900) and g.cell_area == 20.0
```

---

## 3. 物理模型与数值方法

### 3.1 变密度 Darcy 流（等效淡水头）

采用等效淡水头 `h`，密度耦合通过浮力项进入：

\[
\mathbf q = -K\left(\nabla h + \epsilon(C)\,\mathbf e_z\right),\qquad
\epsilon(C)=\gamma C,\qquad
\gamma=\frac{\rho_{sea}-\rho_{fresh}}{\rho_{fresh}\,C_{sea}}
      =\frac{25}{1000\cdot 35}=7.142857\times10^{-4}.
\]

当 `density_contrast=0` 或 `density_coupling=false` 时 `γ=0`，浮力项严格消失
（检查 2 验证此时无驱动流、均匀场不漂移）。

隐式 Euler 水量平衡（单位体积储水 `S_s/dt`）：

\[
\frac{S_s}{dt}(h^{n+1}-h^n)+\nabla\!\cdot\!\mathbf q^{n+1}=Q_w,
\]

离散为五点模板 `A h = rhs`，系数 `cx=Kx/dx²=1.5e-7`、`cz=Kz/dz²=3.75e-6`，
**垂向/水平系数比 `cz/cx=(dx/dz)²=25`**，强各向异性。边界：

- 左边界（海岸）规范方案为定水头 `h=595 m`（半单元格 Dirichlet，对角加 `2cx`、
  RHS 加 `2cx·h_b`）+ 定浓度海水 `C=35`；
- 右（内陆）、底、顶为无流；四个守恒检查的所有边界均为无流（transport 与 flow
  双封闭）。

### 3.2 300×900 生产求解器：交替线松弛几何多重网格

直接稀疏 LU 在该网格上需要约 **3243 万非零元、峰值 RSS 530.5 MiB**（本机实测，
已超过 520 MiB 红线），因此生产路径是**纯 NumPy、矩阵自由、O(n) 内存**的几何
多重网格（`coastal_salt/flow.py`）：

- **平滑子为交替线松弛**：沿轴 0 对全部 z 列向量化 Thomas 扫描（一次精确求解
  所有强方向三对角列），再转置复用同一 Thomas 实现完成全部 x 行扫描；每个
  V-cycle 做 2 次 z 扫描 + 2 次 x 扫描前平滑与同样的后平滑。点 Jacobi 在
  25:1 各向异性下会发散，z-only 线松弛则在全局 x 模态上停滞——zx 交替是
  关键。
- 8 层层级 `[(300,900),(150,450),(75,225),(38,113),(19,57),(10,29),(5,15),(5,8)]`，
  坐标插值限制/延拓保持常数场（误差 ~1e-16），最粗 ≤8×8 层用稠密 `np.linalg.solve`
  精确求解。
- 残差停机用 `math.sqrt(Σr²)`（避免多线程归约的容器性能陷阱）；层级与粗矩阵
  在 `FlowSolver` 上缓存，同一方案的所有时间步复用。
- 实测规范算子冷启动 **34 个 V-cycle / ~4.6 s** 达到相对残差 7.2e-8，头场最大值
  586.35 m，与 scipy SuperLU 参考解 586.35 m 一致；暖启动约 26 cycle / 3.3 s。
- **后端按网格规模选择**：`n_cells ≤ 20000`（四个守恒场景最大仅 40×60=2400）
  直接用矩阵自由 Jacobi-PCG（数百次迭代、1e-11 级，小场景单次 1–11 ms，且与
  历史验证路径完全一致）；300×900 走线松弛 MG。任何后端残差不达标时依次尝试
  Jacobi-PCG 抛光 → SciPy Jacobi-CG（可选）→ 原点 Jacobi MG 兜底，并在
  `info` 中记录实际 `backend`、`cycles`、`rel_residual_final`、`accepted`。

> 容器性能注记：本环境的 OpenBLAS 0.3.31 默认线程池在 27 万元素的小归约上病态
> 缓慢（`np.linalg.norm` 一次 38 ms，单线程 0.052 ms）。包在
> `coastal_salt/__init__.py` 导入 NumPy **之前**用 `os.environ.setdefault` 钉住
> `OPENBLAS/OMP/MKL/NUMEXPR/VECLIB_MAXIMUM_THREADS=1`；`conftest.py` 同样处理；
> 内存探针子进程的环境由 `benchmark.py` 显式传入。调用方已显式设置线程数时
> `setdefault` 不会覆盖。

### 3.3 保守输运与质量账本

面盐通量为对流（一阶迎风）+ Fick 弥散：

\[
f = q\,C_{up} - \phi D\nabla C,\qquad
C^{n+1}=C^n+\frac{\Delta t}{\phi}\left(-\nabla\!\cdot\!\mathbf f+S_w\right).
\]

**每个内面只有一个共享通量数组**，相邻单元 telescoping 精确抵消；封闭边界通量
恒为零。`MassLedger` 从同一套通量与井源逐段累计，并独立核对离散恒等式：

\[
M_1-M_0 = -B_{out}+W_{salt},
\]

其中 `B_out` 为通过域面的累计向外盐通量，`W_salt` 为带符号井盐源
（注入为正、抽水按屏幕段实际浓度为负）。所有验收场景闭合相对误差在
**1e-16–1e-17**（双精度舍入水平）。严格模式下闭合超 `ledger_tol_rel` 会抛错，
绝不静默继续。

时间步：固定 `time.dt` 的方案直接使用；自适应方案由 CFL（对流/显式扩散/井屏
衰减）与 `dt_max` 共同确定，并受 `max_steps` 预算约束（超出时按
`duration/max_steps` 放大步长）。流场默认每 `flow_refresh_steps` 步重解，
井流量符号/数值变化时立即重解。

### 3.4 井与井口出水盐度

井以总流量 `Q` [m²/s per m 宽度] 给定，分配到 `n` 个屏幕单元：

\[
q_{cell}=\frac{Q}{n\cdot dx\cdot dz}\quad[1/s].
\]

- `Q>0` 注入：向屏幕单元加 `q_cell·C_inj` 的盐源，记录注入水量/盐量；
- `Q<0` 抽水：从屏幕单元以当前浓度移除 `q_cell·C_screen`，
  **出水盐度 = 累计采盐量 / 累计采水量**（逐时间步 flow-weighted，等价于
  屏幕浓度按取水量加权），而不是某一步的瞬时浓度。
- 井的解析位置支持 `x/z`（自动 snap 到最近单元中心）或显式 `i/j`；
  `screen_cells` 或 `screen_height` 控制屏幕长度。
- 分段调度 `[[t_s, Q], ...]` 与遥测缺失共用同一个 `StationFeed` 解析路径，
  因此“符号切换”和“数据缺口”在数值上是同一套机制。

### 3.5 盐楔提取

`wedge.extract_wedge` 在底排从海岸向内陆找最后一个浓度 ≥
`threshold_frac·C_sea`（默认 0.5×35=17.5 kg/m³）的单元，用相邻单元线性插值
给出亚单元 toe 坐标；逐列做垂向阈值穿越插值得到界面深度 `interface_z[i]`，
并统计咸水单元数与海水当量体积 `Σ φ·clip(C)/C_sea·V`。状态机为
`ok / no_wedge / full_intrusion`。

---

## 4. 泵站遥测缺失：盐质量不删除

`telemetry.py` 中 `PumpDataFeed` 按井的 `station`（缺省用井 id）注册
`StationFeed`。每个采样点的速率可以是数值、`None`、`NaN` 或
`"NA"/"--"/"missing"` 等文本；解析结果 `ResolvedRate(rate, status, ...)` 带
数据质量状态，并且**解析出的同一个速率同时驱动流求解的水源、输运的盐源与
账本/序列记录**——不存在绕开账本的零化路径。

| 策略 `missing_policy` | 缺口时刻的解析速率 | 状态 |
|---|---|---|
| `hold_last`（默认） | 沿用上一个有效采样速率；此前若无有效样本则用 `fallback_rate`（默认 0） | `held_last_known` / `missing_fallback_zero` |
| `zero` | 解析为 0（不抽不注 → 不移动盐），账本照常闭合 | `zero_for_missing` |
| `raise` | 抛 `TelemetryError`，由严格调用方处理 | — |

未知站点同样返回显式的零速率 + `missing_fallback_zero` 记录（一条可见的
账本决策，而非静默）。

检查 5 的关键证据（`reports/verification_report.json` 第 5 项）：

- `hold_last` 缺口运行与完整遥测运行的**最终浓度场最大绝对误差 = 0.0**、
  质量相对误差 = 0.0（确定性、同路径位级复现）；
- 缺口期间记录 **30 次**缺失解析，序列状态包含 `held_last_known`；
- `zero` 策略闭合相对误差 8.09e-17，最小浓度 11.988 ≥ 0，无 NaN/负场；
- hold-last 闭合 4.90e-17。

---

## 5. 四项守恒检查（任务指定情形）

`python -m coastal_salt.verify` 的检查 1–4 与任务逐条对应，指标来自
`reports/verification_report.json`：

| # | 情形 | 内置载荷 | 实测关键指标 |
|---|---|---|---|
| 1 | **封闭边界** | `closed_conservation_payload(40,60,steps=80,dt=20000)`，四壁 flow/transport 全封闭，blob 初始场 | `M0=M1=106317.84 kg`，`boundary_out=0`，`closure_rel=0`，80 步耗时 0.285 s |
| 2 | **密度差趋零** | `density_zero_payload(32,48,60,40000)`：`density_contrast=0` + 耦合关闭，均匀 C=10 | `γ=0`、最大面速度 0、均匀场漂移 0；另在 64×8 网格上用 Neumann 余弦模解析解（`D=1e-4 m²/s、t=1e5 s`，显式有限体积）核验扩散核：最大绝对误差 **1.65e-5**、相对误差 **3.39e-6**（离散误差量级）；账本闭合 0 |
| 3 | **井流量符号切换** | `sign_switch_payload`：同一井 0–40 步抽水 `Q=-2e-5`（屏幕 C=12），40 步后注入 `Q=+2e-5`（先注淡水 C_inj=0，另测海水注入 C_inj=35） | 抽水 40 步/注入 40 步；采盐 191.80 kg，**出水盐度 11.988 g/L**；淡水注入闭合 4.90e-17；海水注入加盐 560 kg、闭合 1.01e-16；独立序列重算账本误差 0 |
| 4 | **抽灌同刻发生** | `simultaneous_payload(24,48,60,20000)`：P1 抽水 -2e-5（x=150）与 I1 注海水 +1.5e-5、C_inj=35（x=330）从第 0 步同时生效 | 首步相位即 `{P1:pumping, I1:injection}`；P1 采盐 239.89 kg、出水 **9.995 g/L**；I1 注盐 630 kg、注水 18 m³/m；闭合 1.79e-16；序列重算误差 0 |
| 5 | **遥测缺失不删盐** | `sign_switch_payload(missing_gap=True)` + `missing_telemetry_payload("zero")` | 见第 4 节 |
| 6 | **300×900 内存闸门** | `coastal_salt._mem_probe` 子进程跑真实交互方案（24 步预算/20 天，实际 15 步） | 峰值 RSS **101.46 MiB**（SLA 520），13.94 s，闭合 1.38e-16，toe=2990.45 m |
| 7 | **交互提交 p99 闸门** | 真实 stdlib `ThreadingHTTPServer` 临时端口，POST 300×900 方案 n=80+warmup=10 | p50 0.918 / p95 1.191 / **p99 1.333 ms** / max 1.366 ms（SLA 65 ms） |

检查 7 的延迟只覆盖 **JSON 解析 + schema 校验 + 入队**：`POST /submit` 从不
运行 PDE（PDE 在守护工作线程中异步执行），因此求解器再慢也不会污染交互 SLA；
`benchmark.http_submit_p99(n=100)` 用 no-op runner 复测最新一次为 p99=1.36 ms
（同日早前复跑 1.59 ms），`SubmissionService.submit` 进程内 n=200 最新一次
p99=0.097 ms（早前复跑 0.638 ms）。

---

## 6. 性能与 300×900 实测

`reports/benchmark.json`（`python -m coastal_salt.benchmark` 生成）：

| 项目 | 结果（2026-12-11 最终树复跑） |
|---|---|
| 进程内提交延迟 n=200（warmup=20） | p50/p95/p99 = 0.051/0.080/**0.097 ms**，max 0.626 ms，pass（同日另一次 p99=0.638 ms，仍远低于 SLA） |
| HTTP 提交延迟 n=100（localhost 真实 server） | p50 0.876 / p95 1.262 / **p99 1.364 ms** / max 1.402 ms，pass |
| 300×900 内存探针（子进程 `ru_maxrss`） | **peak 101.38 MiB**，13.55 s，15 步，closure 1.38e-16，toe 2990.45 m，pass |
| 同步交互评估 `interactive_payload()`（60 天，含全流程） | **24.7 s**，43 步，toe 2987.94 m，closure 1.53e-16；P-01 出水 0.0 g/L*（早前一次 21.8 s） |
| 标准规范 demo `canonical_payload()`（120 天） | 60.2 s，85 步，toe 3009.5 m，closure 2.17e-17，exit 0 |

\* 规范布局中抽水井 P-01 位于 `x=4200 m、z=250 m`，而初始 toe 在 `x=3000 m`、
该位置底排以下浓度已指数衰减为 0（P-01 屏幕段位于内陆淡水区），因此该**方案
设计**下 P-01 的预测出水盐度就是 0 g/L——这是评估结论而非计算失败；系统对
任意屏幕位置都计算出水盐度，第 5 节的咸水/均匀场场景给出 11.99、9.99 g/L 的
非零结果，HTTP 实时冒烟中 16×24 均匀 C=10 方案的抽水井也返回 9.993 g/L。
若需让规范 300×900 方案本身展示咸水抽取，把 P-01 移到 toe 靠海一侧的底部
屏幕（例如 `x≈2600, z≈40–70`）即可，无需改动任何代码。

内存占用构成（300×900）：主系数 5 个 `(300,900)` float64 数组约 10.8 MiB，
浓度/头/通量/若干工作数组与 MG 层级（各级总量约 2× 主网格）合计在百 MiB 内；
不构造稀疏 LU、不保留全部时间步场（仅保留最终场与序列摘要），故 RSS 稳定在
~102 MiB，距 520 MiB 上限有 5 倍以上余量。

---

## 7. HTTP 服务

```bash
python3 -m coastal_salt.server --host 127.0.0.1 --port 8000 --workers 2
```

| 方法与路径 | 说明 |
|---|---|
| `GET /health` | 存活探针，返回作业数 |
| `GET /` | 服务索引、端点列表、内置示例名、SLA |
| `GET /api/v1/examples/<name>` | 取内置方案：`canonical` `interactive` `closed` `density-zero` `sign-switch` `simultaneous` `missing` |
| `POST /api/v1/submit` | **SLA 路径**：解析+校验+入队，返回 `202 {job_id,status,poll_url}`；校验失败返回 `400 validation_error` |
| `GET /api/v1/jobs/<id>` | 作业状态 `queued/running/succeeded/failed` 与结果摘要 |
| `GET /api/v1/jobs/<id>/field.npy?name=concentration\|head` | 下载最终场（`np.save` 格式，可直接 `np.load`） |
| `POST /api/v1/evaluate?include_field=0\|1` | 同步执行并返回完整 JSON 报告（小方案/测试用；300×900 约 20–60 s） |

提交示例（用内置交互方案）：

```python
import json, urllib.request
from coastal_salt.examples_scheme import interactive_payload

req = urllib.request.Request(
    "http://127.0.0.1:8000/api/v1/submit",
    data=json.dumps(interactive_payload()).encode(),
    headers={"Content-Type": "application/json"}, method="POST")
ack = json.load(urllib.request.urlopen(req))
print(ack["job_id"])
```

作业在守护线程池中运行；服务默认保留每个作业的最终 NumPy 场以供
`field.npy` 下载，作业注册表有 `max_jobs` 上限并在超限时淘汰最旧的已完成
记录以约束内存。服务仅用标准库 `http.server`，无需 Web 框架。

---

## 8. Python API

```python
from coastal_salt import evaluate_scheme, run_simulation, parse_scenario

# 1) 字典 -> JSON 可序列化报告（含 wedge / wells / mass_balance / telemetry / performance）
report = evaluate_scheme(my_scheme_dict, include_field=False)
print(report["wedge"]["toe_x_m"],
      report["mass_balance"]["closure_rel"],
      [w["produced_salinity_g_l"] for w in report["wells"]])

# 2) 或拿到带 NumPy 数组的富结果对象
res = run_simulation(my_scheme_dict)
print(res.c_final.shape, res.h_final.shape)   # (300, 900) (300, 900)
print(res.ledger["closure_rel"], res.flow_info["backend"])

# 3) 只解析/校验
sc = parse_scenario(my_scheme_dict)
```

方案字典的顶层结构：`name`、`grid{ nz,nx,dx,dz,porosity }`、
`physics{ kx,kz,d_x,d_z,rho_fresh,rho_sea,c_sea,density_coupling,
density_contrast,specific_storage }`、`initial{ kind: wedge|uniform|blob|array,
c0,toe_x,transition_width,field }`、`boundaries{ left,right,bottom,top:
{flow:no_flow|head, head, transport:closed|sea|fresh|dirichlet, c} }`、
`wells[{ id, station, x|z 或 i|j, screen_cells|screen_height, rate 或 schedule,
inject_conc, missing_policy, fallback_rate }]`、
`time{ duration, dt?, dt_max, cfl, max_steps }`、
`options{ profile, flow_refresh_steps, mg_tol, mg_max_cycles, mg_warm_cycles,
wedge_threshold_frac, strict_ledger, ledger_tol_rel }`。

落盘：`coastal_salt.evaluate.evaluate_to_files(scheme, out_dir)` 写出
`evaluation_report.json`、`concentration.npy`、`head.npy`、
`wedge_interface_z.npy`（CLI `run` 即调用它）。

---

## 9. 测试与报告

```bash
python3 -m pytest                      # 62 passed（含 1 个 marked-slow 子进程内存闸门）
python3 -m pytest tests/test_conservation.py -v
```

测试布局（`tests/`）：

- `test_grid_schema.py`（21）：300×900 字面形状、各种命名/转置、非法方案 400 级
  校验、γ 计算、density_contrast=0；
- `test_telemetry.py`（8）：四种缺失策略、脏样本文本、未知站点、调度解析；
- `test_flow_solver.py`（6）：算子对称/正对角、线 MG 与 Jacobi-PCG 一致、
  小网格走 PCG / 大网格走 MG 的后端选择、半单元格水头通量、暖启动；
- `test_transport_ledger.py`（3）：封闭箱 40 步守恒到 1e-12、账本带符号公式、
  账本能检出质量不匹配；
- `test_wedge.py`（4）：亚单元插值（417.5 m 算例）、no_wedge/full_intrusion、
  规范初始楔 toe≈3000 m；
- `test_conservation.py`（6）：直接调用 verify 的五个检查函数并断言通过与阈值；
- `test_service_http.py`（8）：真实 HTTP server 的 health/示例/提交/轮询/
  `.npy` 下载/同步 evaluate/400/404/进程内服务/**HTTP p99<65 ms**；
- `test_cli_files.py`（3）：`run` 落盘、`--version`、300×900 一天 demo 冒烟；
- `test_evaluate_api.py`（2）：报告契约与 NumPy 结果形状/后端；
- `test_slow_gates.py`（1，`slow`）：`measure_peak_memory()` 子进程 300×900
  闸门（≤520 MiB 且实测 <200 MiB）。

生成的证据文件：

- `reports/verification_report.json` —— 七项验收的逐检查指标与时间戳；
- `reports/benchmark.json` —— 进程内/HTTP 延迟分位数、内存探针、300×900
  评估计时；
- `/tmp/proto2/` 下保留了求解器选型期的原型实测（LU 530.5 MiB 否决、
  线 MG 收敛曲线等），不属于交付包。

---

## 10. 目录结构

```
coastal_salt/
  __init__.py          # 公共 API + 单线程 BLAS 钉扎（须先于 numpy）
  grid.py              # Grid 与宽容错 grid_from_payload
  schema.py            # Scenario/Physics/BC/Well/Time/Options + parse_scenario
  telemetry.py         # StationFeed/PumpDataFeed + hold_last/zero/raise/fallback
  flow.py              # 五点算子、Thomas、交替线松弛 MG、Jacobi-PCG、SciPy CG 回退
  transport.py         # 守恒面通量、迎风+弥散、CFL 步长
  ledger.py            # MassLedger 质量账本与闭合核对
  wedge.py             # 盐楔 toe/界面提取
  model.py             # SaltWedgeSimulator 时间环、WellResult/SimulationResult
  evaluate.py          # evaluate_scheme / evaluate_to_files
  service.py           # SubmissionService：快速受理 + 守护线程作业 + 字段保留
  server.py            # 零依赖 stdlib HTTP 服务
  cli.py               # verify/benchmark/serve/run/demo 命令
  verify.py            # 七项验收检查与 JSON 报告
  benchmark.py         # p99 / 峰值内存子进程 / 评估计时
  _mem_probe.py        # 300x900 内存探针（输出 MEM_PROBE_JSON）
  examples_scheme.py   # 全部内置方案（canonical/interactive/四个守恒场景/缺失）
tests/                 # 62 个 pytest 用例
scripts/verify.sh      # 一键验收
reports/               # verification_report.json / benchmark.json / acceptance_run.log（实测证据）
pyproject.toml         # 包元数据与 pytest 配置
conftest.py            # 仓库根：BLAS 单线程钉扎
```

## 11. 复现实验与备注

- 所有数字均在本机容器（Linux WSL2，Python 3，NumPy 2.4.6 / SciPy 1.17.1 /
  pytest 9.2.0，OpenBLAS 0.3.31）上以单线程数值核测得；守恒闭合、亚单元
  插值与 hold-last 位级一致等**数值结论是确定性的**（float64、生产路径无随机
  数），延迟、RSS 与耗时属墙钟指标，每次复跑会有几个百分点的波动（README 中
  已给出同日多次复跑区间），但相对 65 ms / 520 MiB 两条红线均有数量级余量。
  `reports/` 下的 JSON 是最近一次 `scripts/verify.sh` 的完整机器可读证据，
  `reports/acceptance_run.log` 为该次一键验收的完整控制台日志。
- `scipy` 不是必需依赖：主求解器与全部验收只用 NumPy；SciPy 仅在主/备后端
  均不达标时作为第二回退被惰性导入。
- 显式输运受 CFL 约束，自适应步长已自动满足；若手动给 `time.dt`，请自行确认
  对流/扩散稳定（`cfl_timestep` 可作为上限参考）。
- 本系统是二维垂向剖面、单位宽度模型；三维/非均匀多层/非饱和带不在当前范围。
