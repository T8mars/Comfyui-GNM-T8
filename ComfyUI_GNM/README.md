# ComfyUI_GNM 1.8.0 · 本地节点

**By:T8star**　[节点下载与更新](https://github.com/T8mars/Comfyui-GNM-T8/releases/latest) · [模型与 SHA-256](https://huggingface.co/t8star/GNM-Comfy/tree/main) · [项目说明](https://github.com/T8mars/Comfyui-GNM-T8)

用一张人物照片保存头型与表情，从视频提取表演，再把控制图、遮罩或网格交给 ComfyUI。节点直接使用宿主 Python。发布包里的 `gnmstudio` 包含本地计算代码，不需要启动桌面整合包、后台服务或浏览器。可与其他工具共用只读模型目录。

1.8.0 保留 16 个节点、8 套示例和全部原有设备选项，默认仍为 auto。节点包不附模型权重或 Python 运行环境。升级前请保留旧目录及其中的 YuNet 文件，按下文迁移后重新启动宿主。将 Load Assets 的 report 接到 Preview Any 核对节点版本和权重状态。

## 从效果图打开工作流

[![01 单图重建，从输入照片到关键点、深度和头部遮罩](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/docs/showcase/01_Portrait.png)](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/docs/showcase/01_Portrait.png)

1. 先按下文安装节点并配置模型。打开 [01 原始 PNG](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/docs/showcase/01_Portrait.png)，保存原文件后拖到 ComfyUI 画布。也可直接载入 [01 JSON](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/example_workflows/01_Portrait.json)。
2. 在 Load Image 选择练习包中的 `portrait.png`，执行队列。核对关键点和遮罩，确认生成了 `role_…/take.npz`。
3. 运行 02 让角色跟随视频，或用 03 导出静态 GLB。单独分析视频可以直接运行 05。

[全部 8 套工作流图和 JSON](https://github.com/T8mars/Comfyui-GNM-T8/blob/main/docs/showcase/README.md)　·　[27 秒视频速览](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/docs/showcase/comfyui-workflows.mp4)　·　[练习素材](https://github.com/T8mars/Comfyui-GNM-T8/tree/main/examples/Workflow-Media/%E7%B4%A0%E6%9D%90)

需另备模型和输入素材。截图或经聊天软件压缩的图片可能丢失工作流信息，遇到这种情况请下载原图或对应 JSON。

## 1.7.0 工作流变化

- **输入与缓存**　通过 PrimitiveString 连接 Load Take 的文件名时，未变更的文件可以复用。替换同名 NPZ、视频或已保存的文件后，再次排队会核查内容版本。直接叠加原生 VIDEO 时，请同步刷新源视频分支。来源过期时会给出提示。
- **资产报告**　需要查看完整状态时，将 Load Assets 的 `report` 接到 Preview Any。补齐 YuNet 等文件后重新排队，报告会跟着更新。日常仅使用模型输出时仍按需加载。
- **连线参数**　用 PrimitiveFloat 或 PrimitiveInt 控制倍率、平滑、超采样等参数时，也要遵守控件范围。错误提示会指出字段，请在上游节点改正后重试。
- **时间轴**　保留连续裁剪后的原片帧号，统一旧参数末帧时长在报告、动画和 MP4 中的处理。经过实际补帧的参数会记录编辑标志。修正单镜头时请连接保留的原始分析结果。

升级后仍可使用原工作流。请完整更新节点目录，包含配套的 `gnmstudio`。在另一个环境使用 Studio 时，两边各自读取模型，不需要互相启动。

## Manager 安装与更新

[Comfy Registry](https://registry.comfy.org/nodes/gnm-t8) 的包 ID 是 `gnm-t8`，发布者 ID 是 `t8star`。在 ComfyUI 的节点管理器搜索 `gnm-t8`，核对发布者后安装并重启。已配置 Comfy CLI 的用户也可执行 `comfy node install gnm-t8`。如平台仍在审核或 Manager 暂未同步，可先用下方 ZIP。

- **环境**　Python 3.10 起，须有与系统和解释器匹配的 LiteRT 发行包。3.10 使用 `ai-edge-litert 2.4.1` 和条件依赖 `typing_extensions`、`backports.strenum`。若出现上游的 Python 3.10 停止支持预告，可用下方实测命令检查本次推理。建议新环境优先使用 3.12。
- **目录**　Manager 目录名通常为 `gnm-t8`，使用根目录入口，子目录 `ComfyUI_GNM` 和 `gnmstudio` 需同时保留。下文命令里的安装目录按实际位置替换。可选渲染清单在 `ComfyUI_GNM/requirements-render.txt`，根目录有精修清单。
- **示例**　8 套工作流位于 `example_workflows`，练习文件位于 `examples/Workflow-Media/素材`。加载 08 前先执行 07。请在素材输入节点重新选择本地文件。
- **升级**　通过原安装渠道更新。由手动安装改为 Manager 管理时，退出宿主，将原有插件目录移出 `custom_nodes` 并备份。若旧版有内置辅助模型，按下方说明迁移。保留外部模型和输出。

## 手动安装

1. 将完整节点包解压到 `ComfyUI\custom_nodes\ComfyUI_GNM`。也可将完整的 GitHub 仓库直接安装到 `custom_nodes` 的一级子目录，保留根目录入口、`ComfyUI_GNM` 与 `gnmstudio` 两个子目录。两种方式选一种，避免重复注册。下方命令按实际目录名调整。实测 ComfyUI 0.49.0 在插件文件夹名含空格或中文时可能列出模板却无法打开。推荐使用英文字母、数字、下划线或连字符，或直接拖入本地 JSON。模型路径可包含中文和空格。
2. 首测组合是 Windows x64、Python 3.12、ComfyUI [76392d8](https://github.com/Comfy-Org/ComfyUI/tree/76392d81864de0f0c19ad147db0d801ae21c89f0)。请使用该 ComfyUI 自己的解释器。在已有大量插件的环境先做副本测试，尤其留意 `typeguard==2.13.3` 与其他插件的要求。以下命令在 Windows 便携版根目录执行，第一行只检查将要安装的包。

```powershell
.\python_embeded\python.exe -s -m pip install --dry-run -r .\ComfyUI\custom_nodes\ComfyUI_GNM\requirements.txt
.\python_embeded\python.exe -s -m pip install -r .\ComfyUI\custom_nodes\ComfyUI_GNM\requirements.txt
.\python_embeded\python.exe -s -m pip check
```

3. 只在使用 `GNM Refine` 时才需要另装 `requirements-fit.txt`。它引入 JAX 等依赖，Windows 优先用 CPU。基础节点使用宿主已有的 PyTorch，插件导入时不替换 CUDA、不自动安装依赖或下载权重。
4. 选好下方模型目录，重启 ComfyUI，搜索 `GNM`。本版有 16 个节点。将 `GNM Load Assets` 的 `report` 接到 `Preview Any` 就能查看模型目录别名和相对位置。打开 `verify` 再排队可核对 SHA-256。未选复检时，实际加载的模型仍会校验。
5. 将 `example_workflows\01_Portrait.json` 拖入画布，替换照片，执行一次。结果保存在宿主输出目录的 `GNM` 子目录。工作流中的示例文件名需要换成自己的素材。

**可选渲染加速**　长片或频繁渲染可在隔离副本内按同样步骤评估 `requirements-render.txt`。Numba 会在首次渲染时编译 CPU 代码，首帧可能更慢，之后同一进程可重复使用。不安装仍可使用 NumPy 渲染。若 pip 检查提示会改动宿主的 NumPy 或其他共享依赖，请先保留当前环境，另建副本验证。

### Linux x86_64 使用 CUDA

在已激活 ComfyUI 环境的终端切换到安装目录。手动包通常为 `custom_nodes/ComfyUI_GNM`，Manager 版为 `custom_nodes/gnm-t8`。Git 安装进入仓库根目录。下面以手动包为例。

```bash
cd /path/to/ComfyUI/custom_nodes/ComfyUI_GNM
python -V
python -m pip install --dry-run -r requirements.txt
# 核对预览，确保不会替换宿主已有的 PyTorch 或其他插件依赖
python -m pip install -r requirements.txt
python -m pip check
nvidia-smi
python -m gnmstudio.cuda
python -m gnmstudio.cuda --models ../../models/gnm --device cuda
```

最后一条命令使用随包样片，模型根目录下应有 `v4_0` 和 `opencv/yunet`，即基础模型组。共用模型时替换为实际根目录。成功结果应显示 `"prediction": "CUDA FP32"` 和 `"valid_frames": 1`。在预测命令末尾加 `--compare-cpu`，会在释放 GPU 模型后重算一次 CPU 参考，打印头型、表情、旋转、平移、内参、关键点与人脸框的最大绝对差。各项单位不同，数值仅用于同一张图、同一项的对照。没有模型时可先运行 `python -m gnmstudio.cuda --library-only`，该项只检查库的校验值和导出接口。

重启 ComfyUI，在示例 01 的 `GNM Load Assets` 选择 `device=cuda`。`auto` 和 `cpu` 保留 CPU 基准，`gpu` 调用实验性 WebGPU。GPU 只负责支持的运算，定位、跟踪、网格和精修分别有自己的执行路径。

同一张图跨系统重算时，反复裁剪可能放大 LiteRT 定位的微小差异。可在连接到 Detect & Track 或 Analyze Video 的 `GNM Load Assets` 上启用 `portable_crops`，Studio 端在「模型与设置」开启「跨平台裁剪」。两端重新跟踪后，自动人脸框会对齐到 1/32 像素，原始关键点和手动固定框保持原精度。开关默认关闭，命令行测试可加 `--portable-crops`。不同解码器、舍入边界和硬件仍可能造成差异，需要相同表演参数时请用 `GNM Load Take` 载入同一份 NPZ。

- 面向使用 glibc 的 Linux x86_64，构建环境为 Ubuntu 22.04、CUDA Toolkit 12.8，链接时使用 glibc 2.28 开发环境。建议使用 Ubuntu 22.04 或更新的兼容环境。系统和显卡驱动仍需符合对应 Python 依赖的要求。计算库自带静态 CUDA 运行时，使用宿主 NVIDIA 驱动。运行时不用安装 nvcc，无需调整 PyTorch 或手动复制 Windows DLL。
- FP32 包含 SM 7.5、8.0、8.6、8.9、9.0、10.0、12.0 的内核和 compute_80 PTX。`tensor` 和 `tensor_exact` 仅为 SM 12.0 提供可选加速，其他设备请先用 `cuda`。架构列表表示编译目标，实际测试范围见验收报告。
- 驱动不可见时检查容器的 GPU 授权、`libcuda.so.1` 和 `CUDA_VISIBLE_DEVICES`。缺库、摘要不匹配时重新完整解压同版节点包，保留 `gnmstudio/cuda/linux_x86_64`。挂载点禁止执行时移到允许加载动态库的目录。无 NVIDIA 设备可选择 `cpu`。

## 模型目录

默认根目录是 `ComfyUI\models\gnm`。从模型镜像手动下载时，把 `v4_0` 和 `opencv` 两个目录直接放到此处。只用节点时无需 Body 和 `opencv/body_assets`。已有权重在数据盘时，向宿主的 `extra_model_paths.yaml` 合并以下内容。替换为自己的实际目录，保留文件中原有的其他配置。

```yaml
gnm_local:
  base_path: E:/AI-Models/
  gnm: |
    GNM
    GNM-backup
```

`root=auto` 按宿主的搜索顺序逐组选择文件。也可固定某个编号与末级目录名。调整附加目录顺序后复核选择。模型与对应元数据必须来自同一目录。发现排在前面的模型不完整或损坏时，修复文件或明确选择另一根目录。

| 用途 | 根目录下的推荐位置 | 官方来源 |
|---|---|---|
| 多人选脸和自动跟踪 | `opencv/yunet/face_detection_yunet_2023mar.onnx` | [OpenCV YuNet](https://huggingface.co/opencv/face_detection_yunet/tree/3cc26e7f1014a5ee5d74a42acee58bafc9d0a310) |
| 头部几何 | `v4_0/shape/gnm_head.npz` | [GNM Head](https://huggingface.co/google/gnm-v4/tree/8d61589a34a9d2edbaf29a36bf280421f3aab632/v4_0) |
| 局部表情，可选 | `v4_0/shape/gnm_openxr_head.npz` | [GNM OpenXR Head](https://huggingface.co/google/gnm-v4/tree/8d61589a34a9d2edbaf29a36bf280421f3aab632/v4_0) |
| 快速跟踪 | `v4_0/glr/edge_xxs/` | [GLR Small](https://huggingface.co/google/glr-v4/tree/e7139c988ea7c1c6f0fc481fc0a5d7198f0f217a/v4_0/tflite/glr_head_small) |
| 可选大模型 | `v4_0/glr/vit_large/` | [GLR Large](https://huggingface.co/google/glr-v4/tree/e7139c988ea7c1c6f0fc481fc0a5d7198f0f217a/v4_0/tflite/glr_head_large) |
| 三维预测 | `v4_0/gmr/vit_large/` | [GMR](https://huggingface.co/google/gmr-v4/tree/d035e2875e132e7b82924862c5e05974b041364c/v4_0/tflite/gmr_head) |
| OpenXR 曲线 | `v4_0/openxr/mapper/` | [Expression Mapper](https://huggingface.co/google/gnm-expression-mapper-v4/tree/90363294a9c1d3cefc2e983c6ab9e75ae34d178f/v4_0/tflite/gnm_head_pca_to_openxr) |

后四行每个目录都放一组 `model.tflite`、`metadata.json`。也支持官方原始目录和已有的 Hugging Face 快照。常规分析和导出使用 YuNet、小 GLR、GMR、Head、Mapper。启用固定框（`fixed_box`）可省去 GLR 和 YuNet，模板预览仅需 Head，回读参数转曲线仅需 Mapper。08 的微笑编辑还需 OpenXR Head。

### 离线迁移和主动下载

- 共享桌面整合包时可直接指定 `GNM-Studio/models`。从 1.6 起，完整离线包在此集中存放全部模型。1.5 版保留启动程序和版本清单时，也能从原位置读取 YuNet，不需要复制或另开 Studio。
- 旧节点或离线版 Studio 中的 `gnmstudio/yunet/face_detection_yunet_2023mar.onnx` 可直接复制到模型根目录下的 `opencv/yunet/`。也可将环境变量 `GNM_AUX_DIR` 指向旧包根目录、原 YuNet 文件夹或共享的 `opencv` 目录。保留原文件名。节点依次检查已选模型根目录、这个变量和随包旧目录。已校验的文件无需再次下载。
- 以下命令在 Windows 便携版根目录运行。前两行指定解释器与路径。第三行仅检查基础模型。最后一行明确授权从 [模型镜像](https://huggingface.co/t8star/GNM-Comfy) 下载缺件，包含 YuNet。模型下载工具不要求启动宿主。可重复指定 `--models` 复用其他模型根目录，缺件只写入首个目录。

```powershell
$python = ".\python_embeded\python.exe"
$tool = ".\ComfyUI\custom_nodes\ComfyUI_GNM\gnmstudio\aux_assets.py"
& $python -I -B -X utf8 $tool --models ".\ComfyUI\models\gnm" --pack basic
& $python -I -B -X utf8 $tool --models ".\ComfyUI\models\gnm" --pack basic --download
```

只缺选脸文件时将 `basic` 换成 `yunet`。运行 08 可单独补 `openxr`，精细定位与大模型复核可补 `large`。如需从原始来源获取，在下载命令后追加 `--source upstream`。未指定时使用 `--source mirror`，失败时不会自动换源。两种来源均按内置 SHA-256 验证，失败不覆盖旧文件。若原片包含多人，请保留自动选脸检查。

只填写 `box` 时，定位器会继续跟踪目标。多人视频请框住一个人，目标丢失且多人仍在画面中时会保留缺帧，避免从初始位置误选另一个人。换镜头、遮挡或交叉后请复核，必要时在目标清楚的一帧做单镜头修正。固定框跳过定位，也不产生精修所需的关键点观测。

## 八个示例工作流

发布版的 `example_workflows` 汇集 01 至 08。以下是前四个入门示例，05 至 08 在后续章节给出参数与用法。独立包的 `extras` 保留后四个示例的兼容副本。

| 文件 | 操作 | 输出 |
|---|---|---|
| `01_Portrait.json` | 替换单人照片，查看定位。多张不同图片选 batch，参考图属于同一个人时选 multi | 深度 PNG、头部选区预览、`role_…/take.npz` 角色卡 |
| `02_Performance.json` | 先完成 01。换成恒帧率视频，默认先试前 3 秒，按镜头改 Trim Video 的起点和时长。已测宿主可保留 audio 连线处理无声视频 | 白模视频与 `performance_…/take.npz`。换角色时只改 Load Take |
| `03_Mesh.json` | 默认读最近的角色卡。frame 填 -1 取首个有效帧，也可读表演文件并选择任意有效帧 | Save 3D Model 输出静态 GLB，另一路预览单帧几何 |
| `04_OpenXR.json` | 读最近保存的参数。channel 填 0～67 或完整通道名，frame 从 0 开始 | 具名 JSON、CSV 和一个可接数值端口的 FLOAT |

需要固定角色时，在 `GNM Load Take` 选择 `output/GNM` 并把 `file` 改成 `role_实际目录名/take.npz`。`@role` 只选最近保存的 `role_` 目录，`@latest` 接受最近保存的任意参数目录。`@animation` 只匹配 07 的 `animation_source_` 目录。这三个快捷名都随文件变化。也可把桌面端的 NPZ 放进 ComfyUI 的 `input` 目录，选择 `input` 后填写相对于该目录的文件名。`start` 包含该帧，`stop` 不包含该帧，填 0 读到文件末尾。

读取本地 output/GNM 下的 `take.npz` 时，若同目录有 `manifest.json`，节点会核对两者的 SHA-256。校验失败请恢复整套原输出。若是在其他工具中合法修改的独立 NPZ，请将其放入 `input` 再载入。报告中的 `manifest_checked` 表示本次是否验证了配套清单。

## 长视频 · 附加示例

[![05 LongVideo 的 12 个节点和 11 条连线，按视频、模型、三维参数与报告分类](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/docs/showcase/05_Wiring.png)](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/docs/showcase/05_Wiring.png)

[下载这张可导入的连线图](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/docs/showcase/05_Wiring.png)　·　[PNG 原图](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/docs/showcase/05_LongVideo.png) · [JSON](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/example_workflows/05_LongVideo.json)

蓝线把同一段视频送入分析和渲染，粉线把参数送到保存与渲染两个分支。下图将 GNM Render Video 的 `mode` 从 `clay` 切换为 `depth`，展示前 3 秒的原片与宿主输出。

![工作流主链与宿主渲染的深度视频，右边的深度与中间的原片同步变化](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/docs/showcase/video-depth.gif)

拖入 `example_workflows/05_LongVideo.json`。此例无需角色卡，本地视频直接连接 `GNM Analyze Video` 和 `GNM Render Video`。先按默认值试 3 秒，检查预览和报告中的有效帧数、切镜帧号、起始时间。将 Trim Video 的 duration 改为 0 可从指定入点处理到片尾。下游需要逐帧 `IMAGE` 或 `MASK` 时使用 02 并缩短选段。

- `GNM Analyze Video` 需要宿主 Load Video 读取的本地文件，允许在前面接 Trim Video 和 Crop Video。内存中合成的视频请先落盘再加载。节点按时间戳扫描原片，分段解码供跟踪和三维预测使用，分段边界不会中断跟踪，也不会切断同一镜头的头型统计。参数使用真实帧时间，报告的 `max_cfr_error_seconds` 表示与平均帧率等间隔时间线的最大偏差。使用只支持恒帧率的下游工具时，建议先转恒帧率。
- 分析和叠加渲染可分别控制 `chunk_size`。默认保留 8 帧，4K 可从 1～2 帧试起。程序根据源画幅自动缩减过大的窗口，按约 256 MiB 的 RGB 浮点张量或一帧确定上限。顺序读取时只缓存转好的 8 位 RGB，解码器、模型和逐帧参数会额外占用内存。每次最多处理 20 万帧，超长素材请分段。
- 分析报告的 `decoder=host_iterator` 表示可用宿主逐帧读取接口。连续跨窗口时复用同一解码器，避免反复从前一个关键帧解码。若宿主接口不同，会使用 `host_components` 分窗读取，长 GOP 视频在此路径上可能较慢。`decode_passes` 记录打开图像解码的次数，不含扫描时间戳。`index_cached=true` 表示同一 VIDEO 和文件状态复用了时间戳索引。切换素材时推荐使用不同文件名。对于已测宿主直连的 Load Video、Trim Video、Crop Video，节点每次排队会按文件完整内容核对缓存。同一队列复用未变原片的摘要，避免每帧重读长片。无法识别上游路径的第三方视频节点会重新执行 GNM 分支。
- 示例默认优先节省内存。并行分析可将 Load Assets 设为 `cache=reuse`，设备选择 `cuda`、`cuda_base`、`tensor`、`tensor_exact` 或 `gpu`。至少 3 帧的自动跟踪选段可重叠执行定位与预测，最多额外保留两帧预测输入。大模型复核还会额外保留至多两帧输入。`pipeline` 中的 `cpu_tracking_cuda_prediction`、`cpu_tracking_tensor_prediction`、`cpu_tracking_mixed_prediction` 或 `cpu_tracking_webgpu_prediction` 分别对应并行 CUDA FP32、Tensor Core、两者混合或 WebGPU。固定框、低内存或 CPU 使用分阶段处理。低内存复核还会遍历一次选段。
- 换角色时，在两个节点之间插入 `GNM Edit / Retarget`。表演接 driver，角色接 target。要复用之前保存的表演，可将 `GNM Load Take` 输出接到 driver，保留原始视频选段供渲染。参数文件不含音轨或原始像素。
- `GNM Render Video` 逐帧编码 H.264，宽度或高度为奇数时复制末列或末行补齐到偶数。CRF 越小画质越高、体积通常越大。输出为宿主原生 VIDEO，连接 Save Video 正式保存，默认 auto 可避免重复编码。缓存文件在宿主临时目录，需同时为缓存和正式输出预留空间。
- Windows 上使用 `cache=reuse`、至少 4 线程，渲染 120 帧及以上、原图不超过 1080p、输出像素数在 720p～1080p 的白模或叠加图，且未开超采样时，可按可用内存自动并行处理 2～3 帧。`render_workers` 是实际并发数。内存紧张请选 `low_memory` 逐帧渲染。
- `source` 请接分析时的同一原视频选段。overlay 和带底图的 points 需要对应画幅。打开 `keep_audio` 可保留第一条可解码的音轨，按画面入点截取并编码为 48 kHz AAC。报告的 `audio_track` 从 0 开始，表示源文件音轨序号。仅有不支持的音轨时可关闭 `keep_audio` 或先转码。原片无音轨时输出无声。音频时码只能精确到毫秒的 MKV 会从首包计样，降低截取尾段时的错位风险，长片尾段可能增加读取时间。使用变帧率、复杂剪辑或多音轨素材时，请复查片头、片尾和口型同步。
- 渲染报告 `source_check=content_and_timing` 表示已核对整个原文件 SHA-256、选段时间及已记录的裁剪。`sample_and_timing` 表示旧档只有文件采样与时间校验，`timing_only` 表示仅检查时序。使用旧档务必核对素材和音轨。新分析在 NPZ 内同时保留整片摘要 `source_content_sha256` 和兼容采样摘要，不保存本机路径。
- **剪辑与帧号**　分析的选段从第 0 帧、0 秒起算。用 Load Take 再截取参数时，保留相对于原选段的帧号和秒数。例如 start 填 1、stop 填 8，导出的曲线包含第 1～7 帧。变帧率素材请按 `seconds` 对齐音画，避免用帧号除以平均帧率。仅输出无声白模时，即使不接原片，也会按保留的时间戳和末帧时长编码。

### 与桌面端对照同一段视频

在 GNM Studio 1.4 或更新版本使用 **导入浮点 RGB 视频**（Ctrl+Shift+O），核对同一原片、选段、裁剪、目标框、定位档和设备。普通视频导入沿用原解码方式，逐像素颜色差异可能放大为连续跟踪差异。1.3 版的 150 帧测试的桌面浮点 RGB 与宿主原生读取结果逐帧相同。若只需继续工作，可直接交换保存的表演 NPZ，避免重新分析。两个产品分别运行，无需启动对方。

### 修正闪光误切或相似画面漏切

02 的 `GNM Detect & Track` 在 `mode=video` 时，以及 05、06 的 `GNM Analyze Video`，都能在 `cut_frames` 指定切镜。先把 `report` 接到 Preview Any。Analyze Video 的 `shot_starts` 列出每个镜头的起始帧，Detect & Track 的 `shots` 列出逐帧镜头编号。

| cut_frames | 用法 |
|---|---|
| 留空或 `auto` | 自动检测，旧工作流沿用此行为 |
| `none` | 整个选段作为一个镜头，适用于单镜头里的闪光误切 |
| `2,5` | **替换整段的自动结果**，从第 0、2、5 帧分别开始新镜头。要保留的自动边界也须填入 |

编号按当前选段从 0 起算，按帧数计算，与时间码或原片绝对帧号无关。只填大于 0 且小于选段总帧数的整数，按严格递增顺序用逗号分隔。显式设置后，报告中的 `cut_frames` 记录采用的边界，`none` 对应空列表。若还要修正某个人物，请先在原始分析节点确定边界。

### 在 05 中修正一个镜头

画面中人脸较多或遮挡后跟错目标时，先在当前选段中找一帧目标清晰的画面。保留原始分析结果，在精修、表情编辑和迁移之前修正。

1. 新建第二个 `GNM Analyze Video`。把同一个 Trim Video 输出接到两个分析节点的 `video`，把 `scope=all` 的模型接到新节点的 `assets`。
2. 将第一个节点的 `params` 接到第二个节点的 `repair_take`。也可用 `GNM Load Take` 读回从 05 保存的原始 NPZ。避免把第二个节点自己的输出接回输入。
3. 在 `anchor_frame` 填清晰帧的编号，从当前选段第 0 帧起算。按该帧实际裁剪后的画幅，在 `box` 填左、上、右、下像素坐标，例如 `60,80,335,476`。关闭 `fixed_box`，`camera` 和 `cut_frames` 留空，沿用原相机内参与切镜边界。
4. 把新节点的 `params` 接到 Render Video 和 Save Take。渲染端的 `source` 仍接原选段。更换保存前缀即可单独保留修正结果。需要精修时，在修正完成之后再接 Refine。

程序从所选帧向前、向后跟踪，按已有切镜边界只重算该镜头的三维结果。其他镜头、帧序和时间戳保持原样。新节点的 `report` 中，`shot_repair` 给出该镜头的起止帧 `first`、`last`、选定帧 `anchor` 和有效帧数 `valid`。帧号均从 0 起算，包含末帧。这个节点不会自动精修，`refit_steps` 为 0。

修正需要相同选段、画幅、帧率、逐帧时间和末帧时长。从 1.4 版起直接分析文件时还会记录裁剪范围和整片 SHA-256，重新封装、换音轨或重新编码后请重新分析。旧版 05 的采样摘要只覆盖长度和首、中、尾最多各 64 KiB，缺少整片摘要或裁剪记录时请自行确认是同一素材。

### 06 双人换位示例

[![切镜后从左侧改选右侧人物，对照修正前后，前一个镜头保持不变](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/docs/showcase/repair-shot.gif)](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/docs/showcase/06_RepairShot.png)

动图以原速的 1/5 回放。切镜后，左图仍跟踪左侧位置，右图的白模跟随原先选中的人物移到右侧。[PNG 原图](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/docs/showcase/06_RepairShot.png) · [JSON](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/example_workflows/06_RepairShot.json)

将配套示例工作流目录下的 `素材/dual.mp4` 复制到宿主的 `input` 目录，拖入 `example_workflows/06_RepairShot.json`。也可以在 Load Video 节点直接选择该素材。这是 768 × 480、共 10 帧的无声示例，使用自动 CPU 模式，无需角色卡、JAX 或大 GLR。

排队运行后，在右侧预览观察跟踪目标。左侧人物在第 5 帧切镜后出现在右侧。第一次分析沿用左侧初始框，第二次分析从第 7 帧的右侧人脸框开始修正。最终叠加应当在前 5 帧位于左侧，后 5 帧位于右侧。修正摘要中的 `first`、`last`、`anchor` 应为 5、9、7。

修正前后的参数分别写入 `output/GNM/dual_original_…` 和 `output/GNM/dual_corrected_…`。成片写入 `output/GNM/videos`。换用自己的素材时，请重新设定两个框、修正帧和选段。原示例里的坐标仅适用于配套视频。

### 07 一次分析，导出两种动画

[![动画 GLB 网格回放和 Live2D 动作文件中的左眼、左眉、嘴部三条参数曲线](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/docs/showcase/07_Animation.png)](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/docs/showcase/07_Animation.png)

左侧使用导出的动画 GLB 逐帧渲染，右侧从 `performance.motion3.json` 读取参数。实际角色的显示效果取决于模型绑定。[PNG 原图](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/docs/showcase/07_Animation.png) · [JSON](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/example_workflows/07_Animation.json)

把 `素材/performance.mp4` 放到宿主 `input`，拖入 `example_workflows/07_Animation.json`。默认取前 3 秒。调整时长后，保留 `GNM Save Take` 的 `animation_source` 前缀，便于在 08 继续。三个保存分支各建目录，均在 `output/GNM` 下。

- **动画网格**　`GNM Save Animated GLB` 接 shape 或 all 资产和参数。输出 glTF 2.0 变形目标动画，米制，Y 向上。`part_frames` 默认每 450 帧分段，`split_shots` 在切镜处分段。单帧片段保存静态网格。权重格式先用 `auto`，读取器不支持稀疏权重时改用 `dense`。部分播放器限制同时支持的变形目标数，此时请缩短分段。
- **时间与缺帧**　`gaps=error` 拒绝缺帧。改为 `split` 仅写连续有效区间。`manifest.json` 包含原时间戳、缺失区间、各段相对入点 `start_s` 和时长 `duration_s`。按入点排列，各段之间保留空白。直接首尾拼接会丢失缺口时长。
- **Live2D**　`GNM Save Live2D` 接 `GNM Expression Curves`。输出 `performance.motion3.json`、`performance.clock.csv` 和含映射的清单。超过 450 帧且启用 `split_long` 时附带短段及索引。仅当播放器只能读取 JSON 且长片出现单精度时钟漂移时，再试用 `performance_sync` 目录下的备选段。这些段用短暂的端点保持抑制漂移，会改变帧间插值。极短帧间隔等特殊时码下可能不生成备选段，请查看清单的 `clock.sync`。CSV 按原片帧号加 1 编号，末尾的 end 行标记结束时间。动作需搭配已有模型，并按模型参数 ID 和范围校准，插件不创建 Live2D 角色。
- **参数映射**　`mapping` 留空默认绑定 11 个参数。可粘贴仅含修改项的 JSON，如 `{"ParamMouthOpenY":{"gain":0.8},"ParamEyeBallX":{"enabled":false}}`，也可粘贴含 `live2d` 字段的桌面预设或导出清单。保留至少一个通道。若有缺帧，先用 Edit / Retarget 修补短缺口，或在 Expression Curves 前插入 Take Range 提取连续有效区间。

### 08 不重复推理，继续编辑表演

先运行 07，再拖入 `example_workflows/08_ResumeTake.json`。`GNM Load Take` 的 `@animation` 读取最近一份 `animation_source_…/take.npz`。`GNM Take Range` 选取第 5～24 帧，按原时间恢复画面与音轨。新分支加少量微笑，保存新参数及叠加视频。自己的视频不足 25 帧时可将 start 和 stop 均改为 0。

- `mode=frames` 时 index 保持 0。`shot` 按镜头、`valid_run` 按镜头内连续有效区间分组，index 从 0 开始。start 和 stop 相对于所选区间，含 start 不含 stop，stop 为 0 取至区间结尾。输出参数保留原选段时间与帧号。
- 要自动关联原片，`source` 直接接 `Load Video` 的完整原文件，不要先截取或裁剪。节点按分析时记录的原片摘要、裁剪范围和逐帧时间重新匹配。`video` 输出可接 `GNM Render Video` 的 `source`。素材重新编码或被替换需重新分析。
- 只用参数时可断开 Take Range 的 `source` 和 `video` 两端连线。旧档没有完整原片信息时仍可截取参数、编辑、生成曲线、导出 GLB 或渲染无声白模。请勿将空视频输出接入其他节点。

## 拆开接线

- **输入与跟踪**　把相同的原始 `IMAGE` 同时接入 `GNM Detect & Track` 和 `GNM Predict Head`。前者的 `track` 接后者的同名端口。`preview` 用于目检，关闭后透传原图。`include_points` 可把 729 点写入报告。`manual` 模式填写原图像素框，例如 `100,80,420,500`，跳过自动定位。`video` 模式需接入实际帧率。打开 `fixed_box` 可在 video 或 multi 模式跳过 GLR，仍保留原有时序或同人多图语义。
- **大模型复核**　在 01、02 的跟踪分支，或 05 的分析分支，将 Load Assets 的 `quality` 改为 `review`。自动跟踪需要小、大两组 GLR。小模型锁定目标和三维预测框，大模型在同一框内复查 729 个关键点和不确定度。复核结果不一致时保留原观测。与小模型定位、同一 GMR 预测设备相比，复核只影响关键点、关键点预览和后续精修，保留原始跟踪框与未精修的三维预测。只需直接预测时保持默认 `fast`。手动固定框跳过两组 GLR。
- **查看复核结果**　把 Detect & Track 或 Analyze Video 的 `report` 接到 Preview Any，查看 `glr_review` 中的 `backend`、`glr`、`accepted` 和 `fallback`。后两项为采纳复核值和保留原值的帧数。自动跟踪在 `cuda`、`cuda_base`、`tensor` 或 `tensor_exact` 时可用 CUDA 执行复核，其他设备两组 GLR 均用 CPU。GMR 是否使用 CUDA 或实验性 WebGPU 由三维预测分支的设备决定。
- **相机内参**　`camera` 留空自动估计。已知相机参数时按 `fx,fy,cx,cy` 填裁剪和缩放后图像的焦距与主点坐标，单位均为像素。`GNM Predict Head` 的 `projection=direct` 用于试验无相机输入的预测签名，此时保持 camera 为空。 同一个 Load Assets 使用 `cuda` 和 `cache=reuse` 时，两种投影首次各建一次计算图，随后共用权重和工作区。切换设备、替换模型文件或释放会话后需要重建。
- **限定目标**　手动框优先于 `MASK`。无透明度的 Load Image 通常提供全零占位遮罩，普通照片只接图像。开启 `strict_mask` 时空遮罩记为无效，关闭时允许全空批次自动定位。单张遮罩可广播，其他批次必须与原图等长。多人画面建议逐段限定目标。自动跟踪可能失跟，尤其需要复查切镜和遮挡处。
- **编辑与精修**　`GNM Template Head` 提供中性模板。`GNM Refine` 在预测后、编辑前接入，使用原始参数保存的 GLR 观测，固定框跳过 GLR 时不能直接精修。`GNM Edit / Retarget` 的 target 接角色，driver 接表演。neutral 指中性帧号，-1 关闭。smooth 控制平滑半径，gap 是允许插值的最大缺帧数。切镜和无效区间分开处理。
- **视频快速精修**　在 05 的 Analyze Video 和 Render Video 之间插入 Refine，另接 scope 选 shape 或 all 的 Load Assets。打开 `fast_video` 后，至少有两帧的连续有效视频组可启用快速求解。它仍使用 JAX CPU，结果可能有细微数值差异。单帧、普通批图和同人多图沿用参考算法。默认关闭，已有工作流保持原行为。把 report 接到 Preview Any，`fast_video_requested` 表示开关选择，`fast_video` 表示是否真正启用，`diagnostics.segments` 列出每段的求解方式。需要回读精修结果时，把 Save Take 也改接 Refine 的 params。
- **头姿与视线**　translation 选 pose 时平移和相机随头姿开关，也可独立选 driver 或 target。eye_strength 默认 -1，随表情强度变化，也可设为 0～2 单独调节。gaze_x、gaze_y 增加向画面右、下的双眼角度，head_yaw、head_pitch、head_roll 增加向右、向下和顺时针的头部转角。
- **局部表情**　将 shape 或 all 组连接到 Edit 的 assets，准备 Head 与 OpenXR Head 两个模型。在当前表演上叠加 smile 微笑、blink_left 左眼闭合、blink_right 右眼闭合、jaw 张口、brows 抬眉、pucker 噘嘴或 cheeks 鼓腮，范围均为 0～1。初次建议从 0.1～0.3 试起。全部为 0 时无需额外模型。此处使用的 OpenXR Head 和导出 68 路曲线所需的 Mapper 是两组独立文件。
- **控制图**　`GNM Render Pass` 每个节点选一个输出层。深度近白远黑，视频默认按镜头固定范围。near、far 以米计，填 0 使用自动范围。width 与 height 同填 0 沿用素材画幅，yaw、pitch、roll 以度计。overlay 需要连接同尺寸原图。深度图可接匹配的 Apply ControlNet，白色选区的 `MASK` 可接局部重绘或 ImageCompositeMasked。人脸几何不含头发和遮挡物，必要时与外部遮罩相交。
- **遮罩交接**　采样优先将 Render Pass 的 `MASK` 直接接到 `Set Latent Noise Mask`。必须经 PNG 中转时，用 `Mask To Image` 保存 RGB 图，回读用 `Load Image (as Mask)` 的 red 通道。本次测试的 ComfyUI 0.49.0 + PyAV 19.1.0 会把灰度 PNG 纯白读为约 0.9961，RGB PNG 的白色仍为 1。
- **三维**　`GNM To Mesh` 输出宿主原生单帧 `MESH`，米制、Y 向上。`MeshToFile3D` 转换为 GLB 后接 `Preview3DAdvanced`。示例 03 使用 Create Camera Info 按网格自动取景。显示过小时可点预览框下方倒数第二个四角图标适配，再拖动旋转。旧宿主缺预览节点时，删除预览分支，保留原生 SaveGLB 保存分支。输出是无贴图几何，不含角色发型、服装或完整骨骼绑定。
- **表演与曲线**　`GNM Expression Curves` 同时保存通道名、时间戳、有效标记、眼动、旋转和平移。`GNM Save Take` 接 params 保存可回读的 NPZ 与清单，接 curves 保存 JSON 或 CSV。两条线同时连接时，应使用同一组参数生成曲线，避免把编辑前的表情、头姿或原先的末帧时长与编辑后的参数混存。无效帧的曲线取值为 0，按 `valid` 区分。更改导出格式只需重跑保存分支。每次写入新目录，不覆盖旧作品。

## Tensor Core 三维预测

1. Windows x64 或 Linux x86_64 配合兼容的 NVIDIA 驱动使用。Tensor Core 扩展目标为 `sm_120`。保持宿主现有 Python、PyTorch 与 CUDA 环境。先在 05 的分析用 Load Assets 中选择 `device=cuda` 生成 FP32 对照，保持相同素材、裁剪、阈值、定位方式与选段。
2. 将该节点的设备改为 `tensor` 后再次排队。该模式仅加速 GMR 三维预测。定位与大模型复核仍用 CUDA 档原有算法。运行中抽帧与 FP32 比较，超过精度限制会回退。抽查无法保证每帧完全一致，请按项目要求对照细微表情、视线和头部运动。
3. 如需逐帧比对，选择 `tensor_exact`。该模式双算并保留 FP32 输出，耗时可能更长。只需 CUDA FP32 结果时直接选 `cuda`。Tensor Core 扩展不可用时可回退 CUDA FP32。若 CUDA 本身不可用，请选择 `auto` 或 `cpu`。
4. 同一扩展还可在支持的设备上加快 CUDA FP32 的层归一化和转置，保留 FP32 运算顺序。报告中的 cuda_fused_graph 为 true 表示使用融合图，false 表示使用基础 CUDA 图。小画幅和短片不一定提速。要对照原版 CUDA，在 Load Assets 中选择 `cuda_base`，只替换本节点的 GMR 预测图，GLR 跟踪和复核保持不变。也可在单独测试进程启动前设置 `GNM_CUDA_FUSED=0`，无需修改系统环境。
5. 在 Analyze Video 的报告、Save Take 的清单或 Load Take 的报告中查看 `prediction` 和 `tensor_core`。`requested` 表示选择的设备，`backend_name` 表示实际交付结果的后端，`checks` 是复核帧数，`tensor_frames` 和 `fp32_frames` 是两条路径交付的帧数，`fallback_reason` 说明回退原因。统计对应当次预测，后续切片不重新计数。镜头修正另看 `shot_repair` 或清单的 `latest_repair`。01、02 的 Predict Head 保留原单一参数输出，Tensor Core 运行信息也会记入宿主控制台。

## 内存和兼容性

- `scope` 可选 all、track、predict、shape、mapper，分开加载可减少无关分支重算。quality 选 fast 对应小 GLR，选 quality 对应大 GLR，选 review 对应大模型复核。device 选 auto 或 cpu 使用 CPU 基准。Windows x64 和 Linux x86_64 的 cuda 需要兼容的 NVIDIA 驱动，使用独立 CUDA FP32 预测，支持部分定位运算与 CPU 协作，详情见 `tracking` 和 `tracking_acceleration`。`gpu` 为实验性 LiteRT WebGPU 路径，定位留在 CPU，三维预测交由 WebGPU。正式制作前可用相同素材与 CPU 对照。设备选择不影响 JAX 或网格渲染。
- `reuse` 在同一阶段复用模型，切换加载节点后会释放该阶段先前的权重。`low_memory` 每次完成后立即释放相应模型，适合与大模型混合排队。ComfyUI 的工作流结果还有独立缓存，因此完全相同的队列可能直接复用旧结果。要保留不同导出，请更改文件前缀并确认输出路径。
- 若在文件管理器移走 GNM 保存目录、其中的文件或 Render Video 的临时 MP4，重新排队时会重建缺失的相应分支。宿主自身的 Save Video、Save Image、Save 3D Model 有独立缓存，另存请修改各自前缀。换模型后建议观察 Load Assets 报告并开启 verify，原位替换且恢复修改时间也会按系统变更记录复核。
- 1080×1920、450 帧的单个 RGB float32 批次约占 10.43 GiB，输出和遮罩还需额外内存。对大批次，GNM 会在分配预览、选区或渲染输出前检查可用内存和交换空间。宿主拆帧发生得更早，用 02 时请在拆帧前截短片段，并先把变帧率素材转为恒帧率。需要保留原始逐帧时间戳时用 05。
- 02 使用宿主 Get Video Components 预先拆帧。若视频内容或音轨已改变，而宿主仍返回 GNM 见过的同一批图像对象，插件会拒绝混用旧批次。请改名后在 Load Video 重选或使用 05。首次接收图像、经过第三方处理或宿主缺少当前队列接口时，无法反推上游解码缓存是否最新。
- 插件会检查宿主中断请求。模型首次打开、单次底层推理或 JIT 编译可能需等当前步骤返回。切换镜头、设备和权重后检查模型报告。曲线和参数默认只写入本机的宿主输出目录。 本插件保存节点先写临时目录，整组成功后才移到 `output/GNM`。中断不会撤回此前已完成的独立分支或宿主保存节点。
- ComfyUI 保存的 PNG、MP4、GLB 等文件可能内嵌工作流、输入文件名和参数。GNM 的缓存标识使用摘要。分享任何文件前请复核元数据及其他节点的输入，若无需保留工作流，可在测试过的宿主上使用 `--disable-metadata` 启动选项。
- 升级时只替换节点包，保留外部模型和工程。卸载时停止宿主并移除本插件目录即可，避免删除其他插件共享的 Python 包或模型。
