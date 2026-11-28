# Ex2 · Task 1 小组键盘示范录制指南

这一阶段要做的是**亲自驾驶仿真小车，按屏幕上的指令找到指定颜色的旗子，并保存驾驶过程**。从开始录制到到达目标，成功保存一次就得到一条示范（episode / trial）。模型训练在后续任务进行。

## 1. 打开终端，进入作业目录

以下命令适用于 Linux。在自己的项目仓库根目录打开终端，然后执行：

```bash
cd ex2_imitation_learning
```

第一次在自己的电脑上运行时，用 Python 3.12 或更新版本建立环境。下面以 Python 3.12 为例：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/check_install.py
```

看到检查结果为 `OK` 后再开始录制。如果这个目录里已经有配好的环境，每次新开终端进入作业目录后只需执行：

```bash
source .venv/bin/activate
```

录制需要桌面窗口。macOS 用户启动录制脚本时，把下文命令开头的 `python` 换成 `mjpython`。

## 2. 启动录制窗口

下面以负责**前 15 张单旗地图、前 10 张多旗地图**的组员为例。将 `alice` 换成你自己的名字。两条命令分开运行，一次打开一个窗口。两种场景使用同一个个人数据目录，方便最后交给小组合并。

**单旗**（一张地图只有一面旗）：

```bash
python scripts/record_demos.py --operator alice --split train --start-index 0 --speed 0.5 --root data/alice_human
```

**多旗**（一张地图有多面不同颜色的旗，先读指令）：

```bash
python scripts/record_demos.py --operator alice --split train_multi --start-index 0 --speed 0.5 --root data/alice_human
```

| 命令部分 | 含义 |
|---|---|
| `--operator alice` | 将驾驶者姓名写进每条示范的元数据。 |
| `--split train` / `train_multi` | 选择单旗 / 多旗地图。两组地图独立编号，都从 0 开始。 |
| `--start-index 0` | 打开这个 split 的 0 号地图。换成组内分配给你的起始编号即可。 |
| `--speed 0.5` | 半速播放，给驾驶者更多反应时间。按仿真时间仍是每秒录制 20 帧。 |
| `--root data/alice_human` | 录到自己的数据目录。把目录里的名字也换成自己的；以后续录使用同一路径。 |

## 3. 录第一条：先按 6，再驾驶

1. **单击仿真窗口**，让它接收键盘输入。右上角看 `instruction`。例如 `navigate to the yellow flag` 就是去黄旗。场景中的旗子长得像**白杆顶端的彩色圆柱**。
2. **按主键盘数字 `6`**，确认左上角从 `READY / rec off` 变成 `RECORDING`，再按方向键。如果看界面时已经超时，按 `Backspace` 重开当前起点，再按 `6`。
3. **根据右下角的前置相机驾驶**。先按一次 `↑` 尝试向前走。如果目标还没进入视野，可以停下、原地转向搜索，再绕过障碍接近目标。多旗场景要始终以文字指令指定的颜色为准。
4. **开到目标旗脚下，让程序自动保存。** 车轴中心进入目标约 0.30 米范围，顶部会显示 `EPISODE ENDED: SUCCESS`。确认右上角 `saved episodes` 比本局开始前增加了 1。结束后显示 `rec off` 是正常的。
5. **每条都要重新按 `6`。** 同一地图录第二条时先按 `9` 换起点，重新读指令，再按 `6` 开始。

### 键盘速查

| 按键 | 动作 |
|---|---|
| `↑` / `↓` | 前进速度增加 / 减少一档，继续减速可倒车。 |
| `←` / `→` | 向左 / 向右调整一档转速。 |
| 空格 | 将前进和转向命令一起清零。 |
| `6` | 开始录制。 |
| `7` | 提前结束录制，足够长的片段保存为 `stopped`，不计成功配额。要录成功示范就直接开到旗子。 |
| `8` | 丢弃当前正在录的片段。 |
| `9` | 同一张地图换起点或朝向；多旗场景还可能更换目标。 |
| `Backspace` | 同一地图、同一起点重新开始，适合碰撞或超时后重试。 |
| `Enter` | 进入下一张地图，从该地图的第一个起点开始。 |

方向键**按一下就改变一档，松手后设定值持续生效**。例如直行时按一次左键，小车持续左转；再按一次右键，恢复直行。忘了按过几档就按空格清零，再起步。录制中切换地图、重开或关窗会丢弃当前未保存的片段。

### 界面怎么看

| 屏幕位置 / 字段 | 你要看什么 |
|---|---|
| 左上角 `READY / RECORDING / ENDED` | 当前是准备、录制还是已结束。 |
| 右上角 `scenario` | 当前地图。例如 `train_multi/00001` 是多旗组 index 1，即第二张地图。 |
| `instruction` / `time` | 本局目标颜色，以及已用仿真时间 / 时限。等待时也会计时。 |
| `set-point` / `executed` | 方向键设定的线速度和角速度，以及环境限幅后接收的命令。 |
| `saved episodes` | **本次窗口**已保存的片段数。重开窗口从 0 显示，之前落盘的数据仍在。手动保存的 `stopped` 也可能计入，因此要结合 `SUCCESS` 判断。 |
| 右下角相机画面 | 机器人实际能看到的前方画面。主视图的绿色射线表示 LiDAR 测距。 |

## 4. 怎样完成分到的 50 条

全组最低要求是单旗 **120 条成功示范、至少 60 张不同地图**，多旗 **80 条成功示范、至少 40 张不同地图**。按每张地图两个不同起点各成功一次来分工，最方便统计。

| 如果你负责第一段 | 地图编号（包含首尾） | 完成量 |
|---|---|---|
| 单旗 `train` | 0–14 | 15 张 × 2 条 = 30 条 |
| 多旗 `train_multi` | 0–9 | 10 张 × 2 条 = 20 条 |

**每张地图的节奏：`6` → 成功保存 → `9` 换起点 → `6` → 再次成功保存 → `Enter` 换地图。** 在自己范围的最后一张地图录完第二条后，正常关闭窗口。程序会继续生成后面的地图，所以要自己看编号。采集中也要包含一些从不利起点成功调整的示范，例如起步时面朝墙，先转出来再去找旗。

**隔天续录举例。** 如果单旗地图 7 的第一个起点已经成功，还差第二条，可以直接从该图的 variant 1 开始：

```bash
python scripts/record_demos.py --operator alice --split train --start-index 7 --start-variant 1 --speed 0.5 --root data/alice_human
```

同一目录会追加新记录。全组正式录制应使用一致的传感器设置，开始前统一 `configs/sensors.yaml`。

## 5. 检查进度，交给小组

在 `ex2_imitation_learning` 目录运行以下命令。把 `alice` 换成自己使用的名字和目录。它只统计该驾驶者已保存的**人工成功示范**，并列出每张地图有几条：

```bash
python - <<'PY'
import json
from collections import Counter
from pathlib import Path

operator = "alice"
root = Path("data/alice_human")
path = root / "meta" / "magni_episodes.jsonl"
if not path.exists():
    raise SystemExit(f"尚未找到录制记录，请检查 --root 路径：{path}")
rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
for split in ("train", "train_multi"):
    counts = Counter(r["scenario_index"] for r in rows
                     if r["split"] == split and r["operator"] == operator
                     and r["outcome"] == "success" and r["synthetic"] is False)
    print(split, "成功轨迹", sum(counts.values()), "不同地图", len(counts))
    print("地图编号 → 成功条数", dict(sorted(counts.items())))
PY
```

交接前正常关闭 viewer，然后把**整个** `data/alice_human/` 文件夹交给负责合并的组员。里面的 `data/` 是逐帧数据，`videos/` 是前置相机视频，`meta/` 包含索引、任务和轨迹来源。各人的文件名可能相同，请保留各自目录，由负责人按 LeRobot 数据集格式合并。课程规定正式示范由小组成员亲自用键盘驾驶。

[课程题面与录制要求](README.md#what-to-record)
