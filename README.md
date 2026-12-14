# EGO Stereo Cloud

从 XHE MCAP 录像生成带原始采集时间轴的彩色局部点云。可在前左图上手动框选，或用手套检测模型自动跟随双手和附近物体。

## 在本机开始

```bash
cd /home/zdh/ego-stereo-cloud
conda activate ffs
sha256sum -c models/SHA256SUMS
```

### 前置双目 · 手动框选

```bash
python scripts/ego_cloud.py ego_datasets/*0006* \
    --select --near 0.15 --far 1.15
```

在去畸变后的左图上拖出矩形，按 Enter 或空格确认。C 选全图，Esc 取消。框选完成后开始加载模型，首帧就绪后打开 Open3D。选框固定在画面上，随头戴相机移动。

程序会输出可复用的像素坐标。如需直接复用之前的框，可运行下面的命令。默认分辨率为 384×256，右下边界不包含在选区内。

```bash
python scripts/ego_cloud.py ego_datasets/*0006* \
    --roi 62 54 354 256 --near 0.15 --far 1.15 --headless
```

- 框选、固定框和双手模式默认逐帧保存到 `outputs/selected/`。录制期间关闭 Open3D 窗口仍会继续导出。重复运行会自动给文件名加序号。
- `--no-rrd` 只预览最新帧，落后时跳帧。加 `--all` 可逐帧查看。
- `--headless` 关闭预览，不能与鼠标框选同时使用。用 `--frames 60` 做短测。用 `--rrd /tmp/demo.rrd` 自定义文件名。
- `--near` 和 `--far` 单位为米，沿前左相机光轴测量。框选在视差估计后进行。

### 自动跟随双手

前置双目快速预览可用下列命令。去掉 `--no-rrd` 即可逐帧导出。

```bash
python scripts/ego_cloud.py ego_datasets/*0006* --hands --no-rrd
```

四目高质量处理用下列命令，支持一次传入多段录像。结果保存在 `outputs/quad/`，不需要手动生成中间文件。处理速度通常低于录制帧率。

```bash
python scripts/ego_quad.py ego_datasets/*.xhe.mcap \
    --margin 0.36 --near 0.15 --far 1.35
```

前左、前右构成主双目，按 768×512、8 次迭代计算。左右侧相机各与同侧前相机组成一组，按 384×256、4 次迭代计算。程序对点云做空间和时序滤波、运动补偿及重叠区域去重。前置已有点的像素优先保留前置结果，侧目补空洞和外围。防抖使用前后各 20 帧的局部窗口，片尾会排空缓冲。坐标系为防抖后的前左参考系，X 向右，Y 向下，Z 向前。

手套检测以校正后的前左图为输入，用框中心附近的深度中值估计手部中心。`--margin 0.36` 将手部包围盒沿 XYZ 正负方向各扩展 36 cm，再按前后深度截取。只检测到一只手时也可工作。短时漏检保留上次位置 0.35 秒，持续丢失后回退到中央区域。范围内的桌面或其他物体也会保留。

### Rerun 回放

```bash
python scripts/view.py outputs/selected/*.rrd
python scripts/view.py outputs/quad/*0006*.rrd
```

选择 `time` 时间轴。四目版的 `scene/roi` 为三维点云，`tracking` 的绿色圆圈标记跟踪中心。可用 `python scripts/view.py rrd verify 文件路径.rrd` 校验文件。导出完成前会使用 `.partial.rrd` 临时文件。内存有限时建议一次打开一份成品。

## 输入、环境和模型

- 读取录制好的 MCAP。需要包含 H.264 头戴视频、对应的 KB 鱼眼标定和 `/tf_static`。前置通道为 `/camera/head/front_{left,right}/video`，四目另需 `/camera/head/side_{left,right}/video`。按时间戳配对，容差 1 ms。可直接传文件绝对路径。
- 本机 `ego_datasets/` 下的 0006 和 0008 是本地软链接。移动原录像后需更新链接或传入新路径。模型和程序无需从原工程加载。
- 本机使用已有的 Python 3.12 `ffs` 环境及项目本地 `.deps/`。补装本地解码与 Rerun 依赖可运行 `python -m pip install --target .deps --no-deps -r requirements-runtime.txt`。新环境可用 `conda create -n ego-cloud python=3.12 tk`、`conda activate ego-cloud` 和 `python -m pip install -r requirements.txt`。确保 PyTorch 支持本机 CUDA。交互模式需要图形桌面。
- 两份模型在本机独立存放，不进入 Git。另行克隆后按 `models/SHA256SUMS` 中的路径放回可信的权重。FFS 使用序列化模型，只加载可信文件。
- `models/ffs/model_best_bp2_serialize.pth` 用于双目视差。手部模型为 `models/yolo/2.0_glove_25110_1204_960_best.pt`，可用 `--hand-model` 指定其他兼容文件。
- FFS 源码及模型的使用条件见 [原始许可](vendor/ffs/LICENSE.txt)，其中第 3.3 节列出非商业研究用途限制。

## 目录与测试

| 路径 | 用途 |
|---|---|
| `scripts/` | 双目、四目、回放三个入口 |
| `ego_stereo/capture.py`、`stereo.py` | 解码、同步、标定与视差 |
| `ego_stereo/region.py`、`hands.py` | 鼠标选区和手部动态范围 |
| `ego_stereo/filters.py`、`motion.py` | 点云滤波与防抖 |
| `ego_stereo/preview.py`、`quad.py`、`recording.py` | 预览、四目融合和 Rerun 写入 |
| `vendor/ffs/` | 反序列化和推理所需的本地 FFS 代码 |
| `tests/` | 无需录像和 GPU 的单元测试 |

```bash
python -m unittest discover -s tests -v
python scripts/ego_quad.py ego_datasets/*0006* --frames 48 --output /tmp/ego-check
python scripts/view.py rrd verify /tmp/ego-check/*.rrd
```
