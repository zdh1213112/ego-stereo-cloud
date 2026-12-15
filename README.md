# EGO Stereo Cloud

从 XHE MCAP 录像生成彩色点云，支持全场景、手动框选和双手动态 ROI。

## 全场景快速运行（双目 / 四目）

安装好环境、配置 FFS 权重后，把下面的文件路径换成你的录像。全场景模式只需 FFS，无需手套模型、鼠标框选或指定距离。

```bash
export MCAP="/path/to/recording.xhe.mcap"
python scripts/check_env.py
```

### 四目全场景 · 融合、去噪、防抖、导出

```bash
python scripts/ego_quad.py "$MCAP" --full-scene
python scripts/view.py outputs/quad/*_quad_full*.rrd
```

四目逐帧离线计算，导出完成后用 Rerun 查看 `scene/cloud` 和前左彩色图 `rgb`。先试跑短片段可在第一行末尾加 `--frames 48`。省略 `--full-scene` 会使用下文的双手跟踪模式。

### 前置双目全场景 · Open3D 预览

```bash
python scripts/ego_cloud.py "$MCAP" --full-scene --no-rrd
```

去掉 `--no-rrd` 即可边预览边逐帧保存到 `outputs/full/`。也可用以下命令关闭实时窗口并导出，再用 Rerun 回放。

```bash
python scripts/ego_cloud.py "$MCAP" --full-scene --headless
python scripts/view.py outputs/full/*.rrd
```

全场景保留校正后可重建的视野，不按距离裁剪。无有效视差的点仍会剔除，四目还会去噪和去重。遮挡区可能有空洞，极远处可能有离群点。请勿将 `--full-scene` 与 `--near`、`--far`、手动选区或手部跟踪混用。

## 1. 安装环境

本项目在 Ubuntu 22.04 x86_64、Python 3.12、RTX 5060 Laptop 上做过短片段测试。默认 FFS 和手部检测使用 NVIDIA GPU。测试环境的 PyTorch 为 2.11.0+cu130，请先确认 `nvidia-smi` 可用。首次安装需要下载数 GB 的依赖。

首次使用时运行以下命令。已有本地副本的用户直接进入仓库根目录。

```bash
git clone https://github.com/XenseRobotics-AI/ego-stereo-cloud.git
cd ego-stereo-cloud
```

以下两种方式任选一种。建议使用新终端，避免已加载的 ROS 或其他 Python 环境向 `PYTHONPATH` 注入旧版本包。

**方式 A · 已有 Python 3.12**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -c constraints-linux-py312.txt
python -m pip check
```

**方式 B · Conda**

```bash
conda env create -f environment.yml
conda activate ego-cloud
python -m pip check
```

下次打开终端后只需重新激活对应环境。安装后可以先运行以下两条命令，不需要模型、录像或 GPU。

```bash
python scripts/check_env.py --cpu
python -m unittest discover -s tests -v
```

`requirements.txt` 和 `requirements-runtime.txt` 记录直接依赖，`constraints-linux-py312.txt` 记录实测环境的完整包版本。其他平台、Python 或 CUDA 组合未验证。

## 2. 设置模型路径

模型由维护者单独提供，Git 中仅包含校验信息。把以下路径换成**当前电脑能访问的模型根目录**，其中应直接包含 `ffs/` 和 `yolo/`。网络共享目录需先挂载到本机。

```bash
export EGO_MODELS_DIR="/替换为实际模型根目录"
```

```text
模型根目录/
├── ffs/model_best_bp2_serialize.pth
└── yolo/2.0_glove_25110_1204_960_best.pt
```

也可以把两个子目录复制到仓库的 `models/` 下，此时不需要设置环境变量。若之前设置过，执行 `unset EGO_MODELS_DIR` 恢复默认路径。环境变量只对当前终端及其子进程生效。

| 使用场景 | 权重与环境检查 |
|---|---|
| 双目手动框选 | 只需 FFS，运行 `python scripts/check_env.py --gui` |
| 双目或四目全场景 | 只需 FFS，运行 `python scripts/check_env.py` |
| 双目或四目跟踪双手 | FFS 和手套权重，运行 `python scripts/check_env.py --hands` |
| 双目无窗口导出 | 只需 FFS，运行 `python scripts/check_env.py` |

默认权重在加载前会与 `models/SHA256SUMS` 核对。仅使用可信来源的权重。显式指定 `--hand-model /path/to/other.pt` 可用其他兼容的本地手套模型，该自定义文件不校验默认哈希。

## 3. 准备录像并验证导出

录像不随 Git 分发。将 `MCAP` 指向一份真实文件，也可以把录像放入 `ego_datasets/`。下文命令均在仓库根目录和同一个终端中运行。

```bash
export MCAP="/替换为实际路径/recording.xhe.mcap"
test -r "$MCAP" && echo "录像可读"
python scripts/ego_cloud.py "$MCAP" --headless --frames 10 \
    --roi 62 54 354 256 --near 0.15 --far 1.15 --rrd outputs/check.rrd
python scripts/view.py rrd verify outputs/check.rrd
```

首次运行会加载模型。录像有足够的同步帧时，终端应显示保存了 10 帧，校验显示 `1 file verified without error.`。重复导出会自动加序号，请使用终端实际打印的文件名校验和播放。

如果暂时没有 GPU 或模型，可在导出命令中加 `--backend sgbm`，用 CPU 验证双目解码与写入。此选项仅适用于前置双目且不启用手部检测。

## 4. 日常使用

### 前置双目 · 手动框选

```bash
python scripts/ego_cloud.py "$MCAP" \
    --select --near 0.15 --far 1.15
```

在去畸变后的左图上拖出矩形，按 Enter 或空格确认。C 选全图，Esc 取消。框选完成后开始加载模型，首帧就绪后打开 Open3D。选框固定在画面上，随头戴相机移动。

程序会输出可复用的像素坐标。如需直接复用之前的框，可运行下面的命令。默认分辨率为 384×256，右下边界不包含在选区内。

```bash
python scripts/ego_cloud.py "$MCAP" \
    --roi 62 54 354 256 --near 0.15 --far 1.15 --headless
```

- 框选、固定框和双手模式默认逐帧保存到 `outputs/selected/`。录制期间关闭 Open3D 窗口仍会继续导出。重复运行会自动给文件名加序号。
- `--no-rrd` 只预览最新帧，落后时跳帧。加 `--all` 可逐帧查看。
- `--headless` 关闭预览，不能与鼠标框选同时使用。用 `--frames 60` 做短测。用 `--rrd /tmp/demo.rrd` 自定义文件名。
- `--near` 和 `--far` 单位为米，沿前左相机光轴测量。框选在视差估计后进行。

### 前置双目 · 自动跟随双手

前置双目快速预览可用下列命令。去掉 `--no-rrd` 即可逐帧导出。

```bash
python scripts/ego_cloud.py "$MCAP" --hands --no-rrd \
    --margin 0.36 --near 0.15 --far 1.35
```

双目和四目都支持 `--margin`，单位为米，默认每侧扩展 36 cm。想扩大到每侧 45 cm，可改为 `--margin 0.45`。

### 四目融合 · 双手动态 ROI、去噪防抖与 RRD 导出

先用前 48 帧验证四目处理和回放。短测文件会单独保存在 `outputs/quad-test/`。

```bash
python scripts/ego_quad.py "$MCAP" --frames 48 --output outputs/quad-test
python scripts/view.py rrd verify outputs/quad-test/*.rrd
python scripts/view.py outputs/quad-test/*.rrd
```

完整处理单段录像时省略 `--frames`。结果保存在 `outputs/quad/`，处理速度通常低于录制帧率。

```bash
python scripts/ego_quad.py "$MCAP" \
    --margin 0.36 --near 0.15 --far 1.35
```

批量处理 `ego_datasets/` 下的所有四目录像，每段生成一个文件。

```bash
python scripts/ego_quad.py ego_datasets/*.xhe.mcap \
    --margin 0.36 --near 0.15 --far 1.35
```

前左、前右构成主双目，按 768×512、8 次迭代计算。左右侧相机各与同侧前相机组成一组，按 384×256、4 次迭代计算。程序对点云做空间和时序滤波、运动补偿及重叠区域去重。前置已有点的像素优先保留前置结果，侧目补空洞和外围。防抖使用前后各 20 帧的局部窗口，片尾会排空缓冲。坐标系为防抖后的前左参考系，X 向右，Y 向下，Z 向前。

手套检测以校正后的前左图为输入，用框中心附近的深度中值估计手部中心。`--margin 0.36` 将手部包围盒沿 XYZ 正负方向各扩展 36 cm，再按前后深度截取。只检测到一只手时也可工作。短时漏检保留上次位置 0.35 秒，持续丢失后回退到中央区域。范围内的桌面或其他物体也会保留。

### Rerun 回放

```bash
python scripts/view.py outputs/selected/*.rrd
python scripts/view.py outputs/quad/*.rrd
```

选择 `time` 时间轴。四目双手模式的 `scene/roi` 为三维点云，`tracking` 的绿色圆圈标记跟踪中心。可用 `python scripts/view.py rrd verify 文件路径.rrd` 校验文件。导出完成前会使用 `.partial.rrd` 临时文件。内存有限时建议一次打开一份成品。

## 输入和许可

- 读取录制好的 MCAP。需要包含 H.264 头戴视频、对应的 KB 鱼眼标定和 `/tf_static`。前置通道为 `/camera/head/front_{left,right}/video`，四目另需 `/camera/head/side_{left,right}/video`。按时间戳配对，容差 1 ms。可直接传文件绝对路径。
- FFS 源码及模型的使用条件见 [原始许可](vendor/ffs/LICENSE.txt)，其中第 3.3 节列出非商业研究用途限制。

## 常见问题

- **找不到模型**。检查 `echo "$EGO_MODELS_DIR"`，根目录应位于 `ffs` 和 `yolo` 的上一级。校验失败时向维护者确认文件版本。
- **CUDA 不可用**。运行 `nvidia-smi` 和 `python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"`，确认驱动、PyTorch 和当前环境匹配。
- **缺少 Tk 或图形窗口打不开**。手动框选需要安装与当前 Python 匹配的 Tk，并在图形桌面运行。服务器上请用 `--headless --roi`，再把成品复制到桌面机回放。
- **导入图形库时报错**。Ubuntu 缺少对应系统库时可安装 `sudo apt install libgl1 libglib2.0-0 libgomp1 libxkbcommon0`。若 Python 缺少 venv 或 Tk，可使用上述 Conda 方式。
- **环境切换后仍导入旧包**。检查 `python -m pip --version`、`echo "$PYTHONPATH"` 和仓库内的旧 `.deps/`。全新克隆无需创建 `.deps/`，也不依赖维护者的 Conda 环境。

## 目录与测试

| 路径 | 用途 |
|---|---|
| `scripts/` | 环境检查、双目、四目和回放入口 |
| `ego_stereo/capture.py`、`stereo.py` | 解码、同步、标定与视差 |
| `ego_stereo/region.py`、`hands.py` | 鼠标选区和手部动态范围 |
| `ego_stereo/filters.py`、`motion.py` | 点云滤波与防抖 |
| `ego_stereo/preview.py`、`quad.py`、`recording.py` | 预览、四目融合和 Rerun 写入 |
| `vendor/ffs/` | 反序列化和推理所需的本地 FFS 代码 |
| `tests/` | 无需录像和 GPU 的单元测试 |

```bash
python -m unittest discover -s tests -v
python scripts/ego_quad.py "$MCAP" --full-scene --frames 48 --output /tmp/ego-check
python scripts/view.py rrd verify /tmp/ego-check/*.rrd
```
