# GNM Studio 1.8.0 与 ComfyUI_GNM

**By:T8star**　[下载正式版](https://github.com/T8mars/Comfyui-GNM-T8/releases/latest) · [模型与校验清单](https://huggingface.co/t8star/GNM-Comfy) · [中文指南](https://github.com/T8mars/Comfyui-GNM-T8/blob/main/%E4%B8%AD%E6%96%87%E4%BD%BF%E7%94%A8%E8%AF%B4%E6%98%8E.md) · [原生节点说明](https://github.com/T8mars/Comfyui-GNM-T8/blob/main/ComfyUI_GNM/README.md)

从参考照建立角色头型，从单人视频提取表情、视线和头姿。可在同一段表演上换头型、调整机位、输出控制图、网格和动画曲线。角色卡保存几何参数，头发、妆容、服装和照片纹理需要在下游工具处理。

[![同一段表演同步驱动两张脸，从左到右为原视频、模板头型、参考照头型](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/docs/showcase/retarget.gif)](https://github.com/T8mars/Comfyui-GNM-T8/releases/download/v1.8.0/GNM-Demo.mp4)

同一段表演，从左到右依次为 **原视频、模板头型、参考照头型**。观察抬眉、张口和转头时两种头型的变化。

[完整演示 MP4 · 2 分 19 秒](https://github.com/T8mars/Comfyui-GNM-T8/releases/download/v1.8.0/GNM-Demo.mp4)　·　[节点速览 MP4 · 27 秒](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/docs/showcase/comfyui-workflows.mp4)　·　[8 张可导入 ComfyUI 的工作流图](https://github.com/T8mars/Comfyui-GNM-T8/blob/main/docs/showcase/README.md)

| [GNM Studio · 桌面整合包](https://github.com/T8mars/Comfyui-GNM-T8/blob/main/desktop/README.md) | [ComfyUI_GNM · 原生节点](https://github.com/T8mars/Comfyui-GNM-T8/blob/main/docs/showcase/README.md) |
| --- | --- |
| [![GNM Studio 打开 First-Take，分屏对照原视频和三维白模](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/docs/gnm-studio.png)](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/docs/gnm-studio.png) | [![工作流 01 的输入照片、人脸定位、深度图和头部遮罩](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/docs/showcase/01_Portrait.png)](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/docs/showcase/01_Portrait.png) |
| 点 **打开示例**，按 **C** 开启分屏，再拖动分隔线，检查原画面与白模是否对齐。 | 保存 [01 原始 PNG](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/docs/showcase/01_Portrait.png) 并拖入画布，选择 [portrait.png](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/examples/Workflow-Media/%E7%B4%A0%E6%9D%90/portrait.png) 后排队。 |

## 1.8.0 更新

- **Python 3.10**　原生节点和推理核心支持 Python 3.10。Windows 程序版新增 3.10 依赖锁，与 3.12 分开校验。完整离线版继续内置 Python 3.12，已有安装无须切换解释器。
- **Linux CUDA**　Linux x86_64 的节点包与源码包随附两份 CUDA 动态库。在「GNM Load Assets」选择 `cuda` 运行 FP32 预测。`auto` 仍使用 CPU，`gpu` 是单独的 LiteRT WebGPU 实验选项。
- **跨平台裁剪**　同一素材在 Windows 与 Linux 重算时，可在 Studio「模型与设置」开启跨平台裁剪，在跟踪用的「GNM Load Assets」开启 `portable_crops`。两端都需重新跟踪，默认关闭。需要完全复用已有三维结果时，直接传递 NPZ。
- **排查环境**　在含 `gnmstudio` 的目录用宿主 Python 运行 `python -m gnmstudio.cuda` 检查动态库与驱动。加上 `--models /path/to/ComfyUI/models/gnm` 可实际预测一帧。详见下方 Linux 步骤与本版验收记录。

### 1.7.0 的编辑与工作流改进

- **找回上次的编辑**　按 `Ctrl+Shift+S` 给工程快照命名。按 `Ctrl+P`，用快照名、素材名或角色搜索。切换工程时可先保存再继续，保存失败会停在当前工程。
- **定位和撤销**　按 `Ctrl+G` 输入 `1:23.500` 或 `83.5` 秒。帧号框支持 `+10` 和 `-10`。换角色、清除角色也能撤销，撤回操作保留当前查看的图层。
- **素材迁移**　只有跟踪结果时也能离线查看关键点。未做分析的快照会提示重新选原件。整组原名照片移到同一文件夹后，选择一张即可尝试按原顺序重连，内容通过校验后才会切换。
- **导出检查**　单帧无效时可跳到最近的有效帧。动画 GLB 和 Live2D 标出选段内第一个无法补齐的缺口。修复了变帧率素材多次裁剪后的原片帧号和尾帧时长偏移。
- **身体动作**　编辑某帧后又跳到别处，写回前可确认目标。深度偏移支持 Enter 确认、Esc 恢复，保存和导出会提醒尚未写入的值。
- **原生节点**　修复同名替换后仍复用旧文件、模型报告过期和连线参数越界的问题。Comfy Registry 发布者 `t8star`，节点包 `gnm-t8`，保留 16 个节点与 8 套示例。桌面端沿用粉白主题。

## 选择安装包

| 用途 | 文件 | 首次使用 |
| --- | --- | --- |
| Windows x64 桌面程序 | `GNM-Studio-Windows-x64-App.zip` | 解压至可写目录，运行 `setup-studio.cmd`，然后双击 `GNM-Studio.exe` |
| ComfyUI 原生节点 | [Manager · gnm-t8](https://registry.comfy.org/nodes/gnm-t8) 或 `ComfyUI_GNM.zip` | 仅保留一种安装方式，按[节点说明](https://github.com/T8mars/Comfyui-GNM-T8/blob/main/ComfyUI_GNM/README.md)配置权重 |
| 开发与构建 | `GNM-Studio-Source.zip` | 包含 Python 源码、测试、示例及构建脚本 |
| 本地完整离线版 | `GNM-Studio-Windows-x64.zip` | 自带环境、模型、FFmpeg 和精渲组件，解压即可使用。此包不在 GitHub 分发 |

GitHub 上的三个 ZIP 均不含模型权重和 Python 运行环境。两个产品可以分别安装、分别运行，也可以共享一个只读模型库。安装一种即可使用对应的功能。

### Windows 程序版首次启动

1. 使用安装了 Tcl/Tk、venv 和 ensurepip 的 Windows x64 完整版 CPython 3.12 或 3.10。在解压目录双击 `setup-studio.cmd`，输入 `Y` 确认后，脚本在当前目录创建 `.venv`，从 PyPI 安装按 SHA-256 锁定的依赖。它不改动系统环境或 ComfyUI 的包。仅检查用 `setup-studio.cmd --check`，已有完整 wheel 目录时可用 `setup-studio.cmd --wheelhouse "D:\GNM-Wheels"`。建好环境后保留程序目录和基础 Python。
2. 打开 **模型与设置**，选择已有的 `v4_0` 上一级目录，点 **保存并校验**。也可以新选可写目录，选 **T8star → 基础模型 → 保存并下载**。基础包包括选脸所需的 YuNet，按需补充身体与动作、精细定位或 OpenXR。选 **原始来源** 可直接从上游取缺件。只在点击下载时访问所选来源，不重复下载已经校验一致的文件。
3. 手动从 [Hugging Face](https://huggingface.co/t8star/GNM-Comfy/tree/main) 下载时，保留同级的 `v4_0` 与 `opencv` 两个目录。全套为 GNM 7 组 11 个文件加 OpenCV 3 个辅助文件。可对照 `SHA256SUMS.txt` 检查。
4. 导出 MP4 请自行准备 FFmpeg，放入程序目录的 `bin\ffmpeg.exe` 或使用 PATH 中已有的 FFmpeg。Mitsuba 精渲使用可选的独立组件，配置方式见源码的 `tools/README.md`。常规渲染无需安装 Mitsuba。

### 软件更新

桌面版按 **F1 → 软件更新**，也可从 **模型与设置** 打开。默认手动检查。选择 **有新版时提醒我** 或 **自动下载并更新** 会立即检查一次，以后在启动时检查，成功检查后间隔 24 小时。自动模式从本仓库的最新正式 Release 获取程序包。下载完成后保存工作、退出所有窗口，再从 `GNM-Studio.exe` 启动即可安装。重启前可取消。

程序对照 GitHub 附件大小和 SHA-256，再逐文件核验。只更新程序、文档与演示，保留模型、工程、设置、运行环境以及已有示例工程。首次启动未完成时，下次启动会尝试恢复并暂停自动更新。成功后可在同一窗口选择 **回退版本**。本地改动或依赖锁变化会中止安装，先备份自己的改动。`.gnm-update` 保存待安装文件、记录和备份，更新期间请勿移动。

从 1.4 或更早版本迁移，请先将本版完整解压到新目录，按需选择原模型和工程路径。源码目录和节点使用各自的 Git 或压缩包更新方式，Studio 不修改 ComfyUI。

## 直接体验桌面版

1. 配置好 Windows 程序版或解压完整离线包后，双击 `GNM-Studio.exe`，完整离线包自带 Python，两种桌面包都无需启动 ComfyUI 或另开服务器。不要在压缩包中直接运行，也不要单独移走启动器。
2. 点击 **打开示例**。拖动时间线，切换 **白模**、**叠加**、**深度** 或 **法线**。示例同时保存 150 帧初始参数和精修结果，无需重新推理。按 **C** 分屏，拖动分隔线。勾选 **查看原始解** 可跳过精修、角色和编辑。
3. 勾选 **用目标角色承接表演** 试用模板头。点 **载入角色**，选择 `data\projects\First-Take\role.npz`，对比另一张参考照的头型。拖动三维画面调整机位。点 **导出作品**，结果默认写入 `data\exports` 下的新目录。
4. 制作自己的素材时，先导入一张正脸照或同一个人的多角度照片，计算三维表演。在 **整理参考照片** 中预览、剔除或调整顺序，重算后 **存为角色**。再导入视频，选 **单人视频**，设置入点、出点，先跟踪预览，再计算三维表演。多人同框时先在原图框选目标。按 **Ctrl+B** 可检查或指定镜头边界，保存设置后重新跟踪或分析。保存工程后保留源素材。跟踪偏离时，在原图上重选目标后按 **Ctrl+R** 修正本镜头。
5. **模型与设置** 可更改模型、工程、缓存及导出位置。模型根目录选包含 `v4_0` 的那一层。完整离线包自带已校验模型，可离线运行。源码运行或模型缺失时，在设置里选下载包，或手动指定已有目录。

离线包按 **F1** 可以打开图文手册。程序目录内的 `中文使用说明.md` 和 `desktop` 下的各篇手册也能离线阅读。在线版见 [中文使用说明](https://github.com/T8mars/Comfyui-GNM-T8/blob/main/%E4%B8%AD%E6%96%87%E4%BD%BF%E7%94%A8%E8%AF%B4%E6%98%8E.md)，完整操作说明见 [桌面手册](https://github.com/T8mars/Comfyui-GNM-T8/blob/main/desktop/README.md) 和 [身体摆姿与贴图](https://github.com/T8mars/Comfyui-GNM-T8/blob/main/desktop/BODY.md)。预览静音，导出 MP4 时可保留原声。示例素材为无声的合成人像。精修使用 JAX CPU，首次编译有等待时间。监看丢失区段和切镜，复杂遮挡建议分段处理。

### 同一帧可以导出什么

![相机不动时的八种输出，上排为关键点、叠加、白模和线框，下排为深度、法线、遮罩和轮廓](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/docs/showcase/render-passes.png)

在示例工程里停到第 16 帧，切换图层查看细节。要检查嘴型，先看叠加图。要给下游流程提供几何和选区，可分别导出深度、法线和遮罩。

### 处理和交付一个镜头

- 在 **逐帧质检** 查看原图像素误差和没有可靠观测的帧。定位到问题镜头后点 **只精修本镜**，沿用当前步数，保留其余镜头。跟错了人时先用 **Ctrl+R** 重新框选。
- 输出面板的 **Mitsuba 精渲…** 可独立选择 CPU 或 CUDA，支持透明 PNG、线性 EXR、序列与带音轨 MP4。先用 16 采样试一帧。长动画也可选 **导出 Alembic 选段 · ABC**，保留同目录的时间信息。
- **身体摆姿 → 视频动作 → 试用示例** 会在本机分析 96 帧单人动作。默认估算前后位移、抵消有稳定背景支持的镜头运动，逐关节恢复短时遮挡。点 **深度与遮挡…** 看曲线和关节来源。动作可另存 NPZ，或导出带贴图的骨骼动画 GLB。纯色背景下，只有开启原地稳脚、未指定焦距且双腿姿态稳定时才可能按原地假设补偿变焦。走动、滑行、移动机位请先关闭稳脚。
- 在 Live2D 映射窗口装入目标角色的参数表，检查 ID 和取值范围。接入说明见 [播放时钟](https://github.com/T8mars/Comfyui-GNM-T8/blob/main/desktop/Live2D_Clock.md)。Blender 导入时查看 [时间和坐标约定](https://github.com/T8mars/Comfyui-GNM-T8/blob/main/desktop/Blender_GNM.md)。

### 怎样选设备

在 **模型与设置** 中点 **本机测速…**。选 Tensor Core 时用内置示例第 85 至 116 帧对照 CUDA FP32，其他选项用第 97 至 104 帧比较 CPU 与 CUDA。请按实测结果选择，再点 **保存设置**。原工程和软件默认值不会因测速自动改变。

- **自动** 使用 CPU，适合建立数值基准或没有兼容显卡的机器。**小模型 · 快速** 适合视频。大 GLR 可用于复查单张照片，计算量较大。
- **CUDA · 精确预测** 用独立 CUDA FP32 库运行三维预测。在 RTX 5090 Laptop 上建议先试此档。小模型定位先做本机一致性检查，通过后由 CUDA 和 CPU 分担计算。自检不通过或开启低内存模式时，定位留在 CPU。直接分析视频可同时定位和预测，已有跟踪时只预测。无需安装 PyTorch。
- **CUDA · 基础 FP32** 保留原版 GMR 计算图。小画幅不一定受益于融合优化。可分两次选择基础和精确预测，再用 **本机测速…** 比较两种图的热运行时间，按实际素材复测。
- **Tensor Core · 加速** 针对支持 SM 12.0 的 NVIDIA 设备，仅用于 GMR 预测。首次、切镜、丢失后恢复及每隔 32 次有效预测与 CUDA FP32 对照，发现超限时从当帧回退。抽查之外仍可能存在数值差异。
- **Tensor Core · 核验** 逐帧运行两条路径，统一交付 CUDA FP32 数值。适合比较精度，双算会增加用时。只需严格精度时，可直接选 **CUDA · 精确预测**。设备不支持扩展但仍能运行 CUDA 时回退到 FP32。两档的实际执行情况都可在分析信息中查看。
- **大模型复核** 需要小、大两组 GLR。由小模型确定跟踪框与预测框，大模型在固定框内复查关键点和不确定度。CUDA 档可加速大模型复核。这个选项有助于检查关键点和精修输入，保留未精修预测的裁剪。
- **视频精修加速** 默认关闭。连续有效视频段可选择按空间约束保留必要顶点，并用完整表情基计算运动损失。依然使用 JAX CPU，精修预算不变。结果有微小浮点差异，交付前请核对口型和眨眼。
- **GPU · 实验** 只将三维预测交给 LiteRT WebGPU，改由 CPU 定位，减少连续跟踪误差。仍需在目标机器上对照口型、眨眼和内存占用。
- **释放模型** 仅回收当前程序持有的模型与缓存。系统和驱动会保留一部分已申请的内存。长片按镜头处理，变帧率素材按时间戳对齐。下游只支持固定帧率时可用 **Ctrl+T** 转换。

若启动异常，在程序目录用 PowerShell 执行以下命令，再打开 `data\diagnostics.txt`。自检会重写该诊断文件。诊断内容含本地路径，分享前请检查。

```powershell
Start-Process -FilePath .\GNM-Studio.exe -ArgumentList '--check-full' -Wait -WindowStyle Hidden
Get-Content .\data\diagnostics.txt -Encoding UTF8
```

### 定格和重复画面的可选加速

导入视频后，选中至少两帧，点「定格优化…」。仅合并同一镜头内连续且逐像素相同的 RGB 画面参与分析，保留原片帧数、切点与时间轴。适合复制画面升帧和静止的定格片段。跟踪与头型的取样会变化。普通实拍、没有重复画面的片段或跨端对照仍推荐「计算三维表演」。

## 独立 ComfyUI 节点

[![工作流 05 的主链、输入视频和 ComfyUI 队列输出的深度视频](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/docs/showcase/video-depth.gif)](https://github.com/T8mars/Comfyui-GNM-T8/blob/main/docs/showcase/README.md)

**只想处理视频，可以直接从 05 开始。** 把 [05 连线图 PNG](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/docs/showcase/05_Wiring.png) 保存后拖入 ComfyUI，在 Load Video 选择 `performance.mp4`。默认输出前 3 秒白模。要得到动图中的深度效果，将 GNM Render Video 的 `mode` 改为 `depth`。

[工作流图册](https://github.com/T8mars/Comfyui-GNM-T8/blob/main/docs/showcase/README.md) · [练习素材](https://github.com/T8mars/Comfyui-GNM-T8/tree/main/examples/Workflow-Media/%E7%B4%A0%E6%9D%90) · [节点安装与参数说明](https://github.com/T8mars/Comfyui-GNM-T8/blob/main/ComfyUI_GNM/README.md)

**Manager 安装**　宿主需使用 Python 3.10 或更高版本，且对应平台要有兼容的 LiteRT 发行包。打开「节点管理」，搜索 `gnm-t8`，核对发布者 `t8star`，安装后重启。已配置 Comfy CLI 时可用 `comfy node install gnm-t8`。首次提交需经平台审核。搜索不到时先用下方 ZIP 安装。切换安装方式前，请退出宿主并将原插件目录移出 `custom_nodes` 备份，保留外部模型和作品。

**ZIP 或 Git 安装**　节点发行包为 `ComfyUI_GNM.zip`。将里面的完整目录解压到宿主的 `custom_nodes`，按节点包内的中文 README 用宿主 Python 检查并安装依赖。发行节点包自带计算代码，不依赖桌面程序或其环境。也可以将整个仓库克隆到 `custom_nodes/Comfyui-GNM-T8`，保留仓库根入口、`ComfyUI_GNM` 和 `gnmstudio`。只装一份，防止重复注册。宿主 0.49.0 加载示例时推荐使用英文目录名。

**Linux CUDA 快速验证**　激活 ComfyUI 环境，进入含 `gnmstudio` 的节点目录。安装依赖前先用 `--dry-run` 检查宿主兼容性。示例使用标准模型路径，目录中需有完整基础模型组，含 `v4_0` 和 `opencv/yunet`。

```bash
python -m pip install --dry-run -r requirements.txt
python -m pip install -r requirements.txt
python -m pip check
nvidia-smi
python -m gnmstudio.cuda --models ../../models/gnm --device cuda
```

请确认返回 `"prediction": "CUDA FP32"`、`"valid_frames": 1`。节点中选 `device=cuda`。完整说明见[原生节点 Linux 指南](https://github.com/T8mars/Comfyui-GNM-T8/blob/main/ComfyUI_GNM/README.md)。需要 NVIDIA 驱动及使用 glibc 的 Linux x86_64。CUDA 计算库随包提供，无需编译或重装宿主 PyTorch。Windows 桌面启动器仅面向 Windows。

可以直接用 `ComfyUI\models\gnm`，也可以把下面配置合并进 `extra_model_paths.yaml` 来复用已有权重。将路径改成实际的模型根目录，保留原有配置。两端可独立改路径。

```yaml
gnm_local:
  base_path: D:/AI-Models/
  gnm: models
```

重启宿主，使用 `examples/Workflow-Media/素材` 的练习文件，或选择自己的素材。在 `example_workflows` 里先开 `01_Portrait.json`，替换照片并排队保存角色。再试 02 表演迁移、03 网格和 04 OpenXR 曲线。02 默认先截 3 秒，测试宿主支持有声和无声两类输入。`05_LongVideo.json` 直接读写原生 VIDEO，默认分段解码，无需角色卡。05 也预设了 3 秒试片，处理整片时将 Video Slice 的 duration 设为 0。`06_RepairShot.json` 用双人视频演示只修正一个镜头。07 将视频表演保存为动画 GLB、Live2D 动作和参数。先完成 07 再开 08，截取原片区间继续编辑。旧版宿主缺少高级 3D 预览时可保留 GLB 保存分支。节点包不会自动替换宿主的 PyTorch 或 CUDA。`quality=review` 启用大模型复核，`fast_video` 在 Refine 节点中。Analyze Video 可连接第二个同类型节点的 `repair_take` 修正单个镜头。视频的 `cut_frames` 可留空自动切镜，填 `none` 忽略闪光，或用 `5,65` 指定新镜头的起点，选段首帧编号为 0。

需要与原生 VIDEO 一起处理同一段 MP4 时，可在 Studio 按 **Ctrl+Shift+O** 导入浮点 RGB 视频。两端独立解码，普通导入保留旧工程行为。原生 Analyze Video 的选段 NPZ 可以重新关联完整视频，恢复原入点和裁剪。对照测试使用相同的 CUDA 快速档与 150 帧双镜头样片，浮点模式两端的输入像素、12 组数组、三维顶点和 68 路曲线最大差均为 0。不同解码器、素材或拍摄条件需单独复核。

## 如何看验收结果

本次测试记录见 [1.8.0 验收报告](https://github.com/T8mars/Comfyui-GNM-T8/releases/download/v1.8.0/GNM-Validation-zh-CN.md)。下方耗时、长片和外部软件结果来自此前的专项验收，未逐项重测的指标仅供参考。

交付目录的《性能及验收报告》列出版本对照、设备设置、运行时间和误差，也分别记录解压后的桌面自检、原生宿主测试和外部软件回读。桌面与节点可各自运行。节点包有 16 个节点和 8 套示例，不携带桌面运行环境、身体工具、Mitsuba 或 GNM 主模型。

- 150 帧双镜头示例中，最后 50 帧单独精修累计 500 步，整片为 1,250 步。完整和加速两种求解方式各按自身的整片结果对照，对应区间 12 组数组均相同。精修仍在 CPU 上运行。
- 在 1080×1920、10 帧/秒的 6,000 帧重复样片上检测到 80 个镜头，逐帧核验参数和保存结果。重复样片用于压力测试，不能据此估计任意长片的跟踪成功率。
- Blender 已回读动画 GLB、ABC 及线性 EXR。Live2D 经 Cubism Native 回读、Cubism Editor 5.3.05 FREE 导入和保存、Viewer 实际播放。请用目标角色核对参数、眨眼与物理控制。

## 源码开发与构建

以下命令用于源码包，已有桌面整合包可跳过。以 Windows x64、含 Tcl/Tk 的完整 Python 3.12 为例。使用 3.10 时选 `py -3.10`，安装清单改用 `desktop/requirements-310.txt`。视频导出和打包需要可用的 FFmpeg，生成启动器需要 .NET Framework 4.x 的 C# 编译器。完整依赖锁定文件只用于新建的桌面环境。

```powershell
py -3.12 -m venv work\venv
.\work\venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\work\venv\Scripts\python.exe desktop\app.py
```

在独立测试环境执行 `python -B -m unittest discover -s tests -v`。宿主对照测试的路径变量见 `tests/test_comfy_integration.py`。已准备兼容的 CUDA 设备时，可用 `GNM_TEST_CUDA=1` 启用加速回归。真实模型测试可设置 `GNM_TEST_MODELS` 指向模型根目录，`GNM_TEST_HEAD` 指向 `v4_0/shape/gnm_head.npz`。本机测速的命令行和窗口回归分别用 `GNM_TEST_DEVICE_BENCH=1` 与 `GNM_UI_BENCH=1`。桌面实机交互测试另设 `GNM_UI_FULL=1`。有兼容设备时可同时设 `GNM_UI_CUDA=1` 和 `GNM_UI_DEVICES=1`。精修缓存对照需 `GNM_TEST_JIT=1`，以 `GNM_TEST_TAKE` 指向 `examples/First-Take/original.npz`。请先将已校验的 `models\v4_0` 放在源码根目录，然后在干净的桌面环境、新的构建目录中执行以下脚本。

```powershell
.\work\venv\Scripts\python.exe -B tools\portable.py --runtime --models --example --output work\build-1.8
.\work\venv\Scripts\python.exe -B tools\build_update.py --build-dir work\build-1.8
.\work\venv\Scripts\python.exe -B tools\package.py --build-dir work\build-1.8 --output work\build-1.8
```

构建离线版前在 `models/v4_0` 准备清单中的 11 份文件，在 `models/opencv/yunet` 和 `models/opencv/body_assets` 准备 3 个辅助模型。`--models` 会校验这 14 个文件并按同样的目录结构复制。只构建程序版可使用 `tools/portable.py --only desktop --launcher --example` 指定新的 `--output`，再以相同的目录执行 `tools/build_update.py --build-dir`。复现含精渲和图文演示的完整版本时，在第一条打包指令中增加 `--render-runtime <已验证的 gnm_render 目录> --guide-dir <图文手册及视频所在目录>`，再按顺序运行其余两条指令。可直接复用完整离线包的 `runtime/gnm_render`。从锁定的离线输入生成精渲环境和执行完整性检查的方法见源码内的 tools/README.md。

单独构建节点时运行 `python tools/portable.py --only plugin --output work/build-node`，随后运行 `python tools/package.py --only plugin --build-dir work/build-node --output work/build-node`。这两步无需桌面运行环境、启动器编译器和模型文件。只打包桌面程序时可在`portable.py` 和 `package.py` 命令里各加 `--only desktop`。

源码内的 `tools/README.md` 给出了设备、版本、镜头修正、编码和长片测试命令。`tools/verify_release.py` 可只读复核随包清单，`tools/validate_portable.py` 可用已解压副本的内置解释器跑真实界面回归。

打包工具按白名单生成四个 ZIP，复读每个条目并输出 SHA-256。源码版已包含本地 CUDA 组件，可用 `tools/build_cuda.py` 和 `tools/build_tensor.py` 配合 CUDA 12.8、MSVC 2022 重建基础库与配套扩展。`tools/benchmark.py` 测跟踪与预测，`tools/compare_curves.py` 逐镜头比较 68 路曲线，`tools/compare_products.py` 跨独立解释器核对两端的参数、网格与渲染，`tools/benchmark_alternating.py` 交替运行当前版本与指定的可信源码副本，`tools/benchmark_signatures.py` 测切换 GMR 相机输入的开销，`tools/benchmark_cuda_sharing.py` 在另备的 CUDA 版 PyTorch 测试环境中检查显存共用与取消，`tools/benchmark_repair.py` 对照 CUDA 单镜头修正的两种执行方式，`tools/benchmark_render.py` 和 `tools/benchmark_export.py` 测渲染与整片编码，`tools/verify_markers.py` 可复核长片测试音轨的同步情况。用 `tools/benchmark_refine.py`、`tools/benchmark_fit_terms.py` 和 `tools/benchmark_fit_windows.py` 复查求解精度、损失梯度和分块边界。若要附带图文手册和演示视频，先使用审阅过的示例截图运行 `tools/manual.py` 和 `tools/demo.py`，再给 `tools/portable.py` 传入 `--guide-dir` 指向这两个成品的目录。第三方声明和修改记录见 [NOTICE.md](NOTICE.md)。

### Comfy Registry 发布检查

在干净的 Git 检出目录中，使用独立环境的 [Comfy CLI](https://docs.comfy.org/registry/publishing)。发布者、版本和依赖见 `pyproject.toml`。运行下面三步只做本地校验。

```powershell
$env:GIT_CONFIG_COUNT = "1"
$env:GIT_CONFIG_KEY_0 = "core.quotepath"
$env:GIT_CONFIG_VALUE_0 = "false"
comfy --skip-prompt --no-enable-telemetry node validate
comfy --skip-prompt --no-enable-telemetry node pack
python tools/verify_registry.py node.zip --tag v1.8.0
```

正式 GitHub Release 触发 `.github/workflows/publish_action.yml`。工作流先核对标签与文件清单，再用 Comfy 官方 Action 提交。仅仓库管理员需要配置发布密钥。平台审核和 Manager 收录状态以 [Registry](https://registry.comfy.org/nodes/gnm-t8) 为准。

## 作者与资源

**By:T8star**　[B站](https://space.bilibili.com/385085361) · [Youtube](https://www.youtube.com/@T8star-Aix/) · [API](https://api.seedance.nz/sign-up?aff=5f4w) · [免费画廊](https://www.openzhenzhen.com) · [在线AI应用](https://www.runninghub.ai/zh-cn/user-center/1907375370302308353/userPost?inviteCode=rh-v1121) · [ComfyUI整合包](https://pan.quark.cn/s/264edb7e36bd) · [huggingface](https://huggingface.co/t8star)

部分链接含邀请参数。可在工作室点 **By:T8star** 查看完整网址、复制或用系统浏览器打开。运行推理无需访问这些网站。
