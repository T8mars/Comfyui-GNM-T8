# GNM 1.8.0 本机复测

## 验证 Manager 安装包

在单独的 Git 检出目录使用官方 Comfy CLI。先运行 `comfy --skip-prompt --no-enable-telemetry node validate`，再运行 `comfy --skip-prompt --no-enable-telemetry node pack` 和 `python tools/verify_registry.py node.zip --tag v1.8.0`。为避免 Git 转义中文文件名，请先按项目 README 配置 `core.quotepath=false`，只影响当前进程。将校验通过的压缩包解压到一个新的 `gnm-t8` 目录，作为 `tools/comfy_queue.py --package` 参数即可通过原生宿主测试根入口。测试工具同时兼容手动安装版的扁平目录。测试副本中的模型替换只使用从给定模型库复制的文件。

从源码根目录运行以下 PowerShell 示例。Windows 测试使用含 Tk 的 x64 Python 3.12 或 3.10，分别采用 `requirements-lock.txt` 或 `desktop/requirements-310.txt`。Python 3.10 构建环境还需另装 `tomli` 读取项目元数据。全部样片均可使用随附的合成人像。请自行保管测试目录，导出的 NPZ、视频和原始测试日志可能包含素材或本地路径。

## 准备

测试使用本地模型。将 `$models` 改成现有模型根目录，也可直接指向独立整合包的 `models`。每次运行创建新目录。保持电源和性能设置一致，在同一硬件上依次执行。不要让多个性能测试同时占用 CPU 或 GPU。

```powershell
$py = (Resolve-Path '.\work\venv\Scripts\python.exe').Path
$models = (Resolve-Path '.\models').Path
$sample = (Resolve-Path '.\examples\First-Take\source.mp4').Path
$out = (New-Item -ItemType Directory -Path (Join-Path '.\work' ('bench-' + (Get-Date -Format yyyyMMdd-HHmmss)))).FullName
$env:TEMP = $env:TMP = $env:TMPDIR = $out
$env:NUMBA_CACHE_DIR = $env:CUDA_CACHE_PATH = (New-Item -ItemType Directory -Path "$out\cache").FullName
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OPENBLAS_NUM_THREADS = '2'
```

## 推理与设备

```powershell
& $py tools\benchmark_device.py "$out\device.json" --models $models --threads 8
& $py tools\benchmark.py $sample "$out\cpu" --models $models --device cpu
& $py tools\benchmark.py $sample "$out\cuda" --models $models --device cuda --pipeline --reference "$out\cpu"
& $py tools\benchmark.py $sample "$out\serial" --models $models --device cuda --reference "$out\cpu"
& $py tools\benchmark.py $sample "$out\review-cpu" --models $models --device cpu --quality review --repeats 0 --reference "$out\cpu"
& $py tools\benchmark.py $sample "$out\review-cuda" --models $models --device cuda --pipeline --quality review --reference "$out\review-cpu"
```

- 首条命令与桌面「本机测速」共用第 97 至 104 帧。后续命令读取完整 150 帧。默认第一次为冷运行，之后 3 次取中位数。`--repeats 0` 只运行一次。切勿拿冷启动与热运行相除。
- `--pipeline` 允许定位和预测重叠执行。CUDA 小模型在一致性检查通过后使用 GPU 前段与 CPU 后段，WebGPU 只做三维预测。移除该参数按两阶段执行。`--device gpu` 指 LiteRT WebGPU 实验路径。仅在相应硬件可用时选择。
- `metrics.json` 记录同一进程内重复误差、阶段时间、有效帧、切镜、通道差和工作集。显存采样含整张卡上所有程序。启动和退出时运行库也可能占用内存。
- `comparison` 中 `frame_max_mm.maximum` 是所有同帧顶点的最大三维距离。`projected_point_difference_px` 汇总每帧 729 点投影距离中位数，`frame_max_projected_px` 汇总每帧最大值。对照图像中的关键点不是三维真值。`peak_shift_frames` 按镜头统计，接近平坦的峰值应结合波形查看。
- 同时持有 PyTorch 和 GNM 的专门测试在 `benchmark_cuda_sharing.py`。只在已有 CUDA 版 PyTorch 和相应依赖的独立测试环境中执行，参数为输出 JSON 路径、`--models`、`--loops 10`、`--hold-mib 1024`。它需额外显存，不能估计所有扩散模型的容量上限。

### Tensor Core、严格 FP32 与回退

```powershell
& $py tools\benchmark.py $sample "$out\tensor" --models $models --device tensor --pipeline --reference "$out\cuda"
& $py tools\benchmark.py $sample "$out\check" --models $models --device tensor_exact --pipeline --reference "$out\cuda"
```

用同一片段、时间顺序、解码和定位方式比较。CUDA 基础库保持可独立运行。SM 12.0 设备可启用扩展中的 FP32 融合图，须匹配模型与指令图。对照原版图时可直接指定 `--device cuda_base` 并另选输出目录。此项只影响当前引擎。也可单独为测试进程设置 `GNM_CUDA_FUSED=0` 关闭自动融合。混合精度使用另外的投影内核。逐帧核验同时计算两种输出并保留 FP32。对照 `tensor_core` 的实际帧数、抽查最大差和回退原因。不能把回退后的结果当作纯 Tensor Core 加速比。只在已有兼容设备时设置 `GNM_TEST_TENSOR=1` 执行实机测试。

## 表情误差

```powershell
& $py tools\compare_curves.py "$out\cpu\take.npz" "$out\cuda\take.npz" "$out\curves.json" --models $models
```

仅比较帧数、首帧编号、时间戳匹配的两个结果。报告列出 68 路的最大误差、95 分位、均值、均方根和最大误差帧（选段内从 0 起算）。只统计双方都有效的帧，单列有效性与镜头标签不一致的数量。以参考片的镜头划分为准，每段各取第一个最大值。正数代表候选结果更迟，毫秒差取实际时间戳。任一波形在该镜头的极差低于 `--threshold`（默认 0.001），或不足两帧时留空。近似并列峰即使帧号相差很大，也可能只有很小的系数差。

## 版本、相机和镜头修正对照

将 `$old` 指向之前版本完整、可信的本地源码副本。脚本会实际导入这个目录中的代码和原生库。没有旧版时可跳过对照命令，单独运行本版测速。

```powershell
$old = (Resolve-Path '.\work\previous\GNM').Path
& $py tools\benchmark_alternating.py $sample $old "$out\alternate.json" --models $models --pairs 4
& $py tools\benchmark_signatures.py "$out\old-signatures.json" --models $models --implementation $old
& $py tools\benchmark_signatures.py "$out\signatures.json" --models $models --reference "$out\old-signatures.json"
& $py tools\benchmark_repair.py "$out\repair.json" --models $models
& $py tools\benchmark_repair.py "$out\repair-review.json" --models $models --anchor 126 --quality review
& $py tools\benchmark_render.py "$out\raster.json" --models $models --baseline "$old\gnmstudio\render.py"
```

交替测试在两个独立进程中分别预热，逐轮交换先后顺序。两份 CUDA 权重同时驻留，需要预留显存。必须核对 12 组数组摘要和有效帧。相机测试用相同的四张裁剪交替调用有、无内参的签名。修正测试的帧号从 0 开始，分别覆盖两个镜头。渲染测试使用同一几何体与机位单独比较光栅化。

## JAX 精修

```powershell
& $py tools\benchmark_refine.py "$out\full" --models $models --repeats 3
& $py tools\benchmark_refine.py "$out\fast" --models $models --fast-video --reference "$out\full" --repeats 3
& $py tools\benchmark_fit_terms.py "$out\terms.json" --models $models
& $py tools\benchmark_fit_windows.py "$out\windows" --models $models
& $py tools\benchmark_fit_windows.py "$out\windows-fast" --models $models --fast-video
& $py tools\benchmark_refine.py "$out\boundaries" --models $models --source "$out\windows-fast" --windows-reference "$out\windows"
```

两条精修命令可以同时增加相同的 `--source` 参数，指向另一份未精修的分析 NPZ。图像、连续视频、不同数量的有效段会改变实际执行步数。先核对步数、帧数、关键点和镜头，再比较曲线、顶点和可见观测的残差。窗口测试覆盖 64、65、66、449 和 450 帧，需要较长时间。

### 单镜头精修对照

先用 benchmark_refine.py 得到同一份原始参数的整片精修输出，然后运行 compare_shot.py。后者沿用整片配置并核对原始文件摘要。命令行帧号从 1 开始，示例的第 106 帧属于第二镜。逐一复查选中镜头是否与整片求解相同、保存前后是否一致，以及邻镜所有数组有无变化。

```powershell
& $py -B tools\benchmark_refine.py "$out\entire" --models $models --steps 250
& $py -B tools\compare_shot.py "$out\entire" "$out\one-shot" --models $models --frame 106 --repeats 1
```

另选输出目录，在第一行加 --fast-video 可复查加速档。不要将两种求解器的结果混作同一基准。

## 长时间运行和编码

```powershell
& $py tools\benchmark_long.py $sample "$out\long" --models $models --copies 40
& $py tools\benchmark_export.py "$out\long\source.mp4" "$out\long\take.npz" "$out\long-export" --models $models --repeats 0
$render = (Get-ChildItem "$out\long-export\applied_*\render.mp4" -File).FullName
& $py tools\verify_markers.py "$out\long\source.mp4" $render "$out\markers.json"
```

前两条命令会生成本地测试视频。第一条只复制原视频包并加入低音量合成测试音，原片必须为恒定帧率、首尾有明显切镜的有效人像。逐块核对时序、切镜和其余数值，并测试 NPZ 存取。内置示例重复 40 次得到 6,000 帧，分辨率与输入相同。若输入为 600 帧的 1080×1920 样片，则用 `--copies 10`。第二条经桌面导出流程编码，随后逐帧验证时间戳、RGB 和音频数据。可给 `benchmark_export.py` 传 `--implementation` 指向旧版源码，再对同一输入用本版传 `--reference` 指向上次输出目录。比较前请检查两次运行的 `verification` 和 `matches` 字段。

最后一条读取源片和成片的单声道 AAC。每 10 秒安排一次短响，检查音轨起止时刻、连续性、每次短响的首尾采样相对于画面的偏移，误差不得超过 1 帧。该检查仅适合本工具生成的 48 kHz 测试音，片长需为 10 秒的整数倍。

## 两端逐项对照

使用两个已解压的成品副本、同一图片和已验证的模型目录。先在独立桌面解释器中保存基准，再用 ComfyUI 的解释器加载原生节点，比较固定框两种相机输入、自动定位、靠左边缘的脸、眼球方向、网格、68 路曲线、8 个全头图层和三个局部选区。两端仅传递本次测试产生的文件。基准 NPZ 含图像、脸部参数与网格，请保存在本地。测试不会上传任何结果。

```powershell
$studio = (Resolve-Path '.\work\check\GNM-Studio').Path
$node = (Resolve-Path '.\work\check\ComfyUI_GNM').Path
$comfy = (Resolve-Path '.\work\check\ComfyUI').Path
$comfyPy = (Resolve-Path '.\work\check\python_embeded\python.exe').Path
$portrait = Join-Path $studio 'data\projects\First-Take\portrait.jpg'
& "$studio\runtime\python.exe" -I -B tools\compare_products.py studio "$out\studio.npz" --sample $portrait --models $models
& $comfyPy -I -B tools\compare_products.py node "$out\studio.npz" --sample $portrait --models $models --host $comfy --package $node --result "$out\node.json"
```

请改用本机实际路径。默认比较 CPU。在支持 CUDA 的同一台机器上，给两条命令同时增加 `--device cuda`，并另选空闲的 NPZ、JSON 文件名。节点网格从 Y 向上的 glTF 转回相机坐标，节点图像从 0 至 1 还原到 8 位，随后逐元素精确比较。任一字段不一致时检查 JSON 与终端提示，其他 Python 或依赖版本可能产生微小舍入差异。

## 宿主安装与升级

从独立宿主的 Python 运行以下命令，`$previous` 指向已验证、已解压的上一版本节点包。脚本在新的目录中复制干净宿主，使用回环地址，依次启动空白、旧版安装、新版升级和移除后的四个状态。不会更换当前宿主的任何文件或包。所有测试文件保留在 `$out` 内。

```powershell
& $comfyPy -I -B -X utf8 tools\comfy_lifecycle.py --host $comfy --previous $previous --current $node --models $models --runs $out
```

各阶段用相同的微型随机权重运行原生 KSampler、VAE 解码、SaveImage 与 SaveLatent。比较潜变量和图像像素，升级前后重放同一份旧提示并核对 12 组参数和控制图。此测试不依赖扩散模型权重，不能用来评估生图画质。完整八套流程另用 `tools/comfy_queue.py`。

## Live2D 计时

需要自备有本地授权且已绑定全部参数的模型，以及安装 live2d-py 的独立测试环境。将 `$livePy`、`$model` 和 `$motion` 设置为该解释器、测试模型的 model3.json 和桌面导出的完整动作文件。

```powershell
& $livePy -B tools\validate_formats_live2d.py --model $model --motion $motion --clock-csv --threshold 0.001 --report "$out\clock.json"
```

同时检查实际播放帧和中点。去掉 `--clock-csv` 并另选输出文件，可复现普通单精度累加时钟的误差。分段文件需核对每段自己的校时表。接入方式见 `desktop/Live2D_Clock.md`。

桌面端 MP4 并行对照可用 `benchmark_export.py`。保持完全相同的输入视频、参数 NPZ、图层与模型目录，先在新输出目录使用 `--serial-render --repeats 3`，再换新目录，省略 `--serial-render` 并加 `--reference 上一次输出目录 --repeats 3`。查看每轮的 `render_workers`、`export_s`、`matches` 和 `verification`。只有实际选择了并行渲染、RGB 和 PCM 摘要相同，才能将两组用作同内容的速度对照。需同时比较内存峰值与冷启动。

## 在离线画布打开随包示例

从源码目录运行下列命令。`$hostPy` 指向带有 ComfyUI 依赖的独立解释器，`$hostSource` 指向干净的宿主源码，`$release` 指向本次交付目录，`$models` 指向包含 `v4_0` 的模型根目录。

```powershell
& $hostPy -I -B -X utf8 -u tools\comfy_queue.py --host $hostSource --package "$release\ComfyUI_GNM" --models $models --serve --practice "$release\示例工作流" --runs "$out\canvas"
```

脚本在新测试目录安装独立节点副本，核对 8 个示例与插件内的文件完全相同，将练习素材按原名复制到测试宿主，关闭外网并只监听本机。打开打印出的回环地址，从工作流列表载入 01 至 08。先运行 01 制作角色，02、03 复用它，04 读取最近一次参数。05 和 06 可独立运行。07 保存动画、曲线与原始参数。08 需要 07 的表演参数和原片。结束时回到终端按 Ctrl+C。自动队列回归请省略 `--serve --practice`，脚本将另外制作带有定时测试音的视频。

## 独立精渲、身体动作与格式回读

安装包内的 `runtime/gnm_render` 只供短时渲染子进程读取。开发时可设置 `$env:GNM_RENDER_RUNTIME` 指向这份完整目录。便携版固定使用自带文件，ComfyUI 不导入这些模块。使用新目录运行下列示例。

```powershell
$env:GNM_RENDER_RUNTIME = (Resolve-Path "$release\GNM-Studio\runtime\gnm_render").Path
& $py -B tools\benchmark_quality.py "$out\render" --models $models --backend auto
& $py -B tools\body_validate.py "$out\body" --body "$models\v4_0\shape\gnm_body.npz"
& $py -B tools\validate_alembic.py --out "$out\abc" --blender $blender --long 6000
```

- 精渲测试复用示例参数，核对 CPU 和指定后端的透明通道、遮罩、EXR 文件头、256 采样、竖幅 1080p、PNG 序列及视频时间戳。需要定位声画时，可另传 `--clock <带单个同步音的变帧率视频> --first 463 --stop 498 --tone 20`。帧号从零开始，结束位置不包含在内，音标秒数相对视频开头。时间测试只将示例几何赋予该时钟，不会从同步视频推理人物。
- 身体动作使用两份桌面内置的检测模型和单人样片。动作保存、三维软件回读及示例再生成见 `desktop/BODY.md`。自编译 ABC 写入器可使用 `tools/build_alembic.py`，依赖离线 Alembic 1.8.13 和 Imath 3.2.3 源码包。工具会先核对摘要。Blender 验证使用本机可信可执行文件，测试项目与日常文件分开保存。
- 已授权的 Live2D 角色可在配套测试环境执行 `tools/live2d_parameters.py --model <model3.json> --out <新文件.json>`，导出参数和范围，再在 Studio 中读取。模型资源与专用 SDK 不随产品分发。
- 两端都可用 `tools/comfy_queue.py` 的宿主验收数据与独立桌面分析结果进行对照。节点的动画和恢复测试开启 `--animation`，单测动作可用 `--animation-only`。已准备隔离扩散模型环境时，用 `tools/comfy_real_diffusion.py` 做混排，`tools/comfy_render_bench.py` 测串行与并行导出。每个工具的 `--help` 列出额外的本地路径参数。不要把这些测试脚本安装进日常 custom_nodes。

### 身体深度、遮挡与相机

```powershell
& $py tools\body_depth_validate.py --model "$models\v4_0\shape\gnm_body.npz" --example --sweep --out "$out\depth.json"
& $py tools\body_focal_validate.py --out "$out\focal.json"
& $py tools\body_camera_validate.py --body "$models\v4_0\shape\gnm_body.npz" --report "$out\camera.json"
& $py tools\body_portrait_validate.py --body "$models\v4_0\shape\gnm_body.npz" --report "$out\portrait.json"
```

第一项用已知骨架与透视、变帧率、不同焦距和噪声做数值验证，并对样片施加遮挡。第二项以独立杆件轨迹验证自标定接受和拒绝条件。第三项用随包的合成人物和程序生成的固定背景制作七段本地视频，对比静态、平移、变焦、滚转和同时改变人物尺度的情形。后者测试平面图像变换，不代表有景深视差的物理相机轨迹。第四项将站立、走近和后退的合成角色编码为 39 段 9∶16 竖屏视频，包含几种局部遮挡，并用相同的纯色背景片段分别启用和关闭原地稳脚假设。用同动作、无变焦无遮挡视频的解算结果核对一致性。关节遮挡统计依赖无遮挡跟踪点，不能当成人工真值。所有临时视频在报告目录下生成。

### 复建精渲环境

使用 Python 3.12 可复用已验证的随包文件。使用 Python 3.10 时请使用 cp310 版 nanobind_backend，执行下方构建命令时加 `--python-version 3.10`，并将 `GNM_RENDER_RUNTIME` 指向新目录。两种解释器的精渲清单不可混用。也可以将下列原始输入分别放入两个独立目录，保持标准文件名。工具仅处理本地文件，所需散列值由 `tools/prepare_render.py` 锁定。

| 目录 | 文件 |
| --- | --- |
| wheels | Windows amd64 的 Mitsuba 3.10.0、Dr.Jit 1.6.0、nanobind_backend 1.0.0 三个 wheel，以及 nanobind 3.1.0 源代码的 LICENSE，重命名为 LICENSE-nanobind.txt |
| llvm | conda-forge 的 libllvm-c20 20.1.8 h830ff33_1、zstd 1.5.7 h534d264_7、libzlib 1.3.2 h6590445_4 中的 LLVM-C.dll、zstd.dll 和 zlib.dll。各自许可文件命名为 LICENSE-LLVM-C.txt、LICENSE-zstd.txt、LICENSE-zlib.txt |

```powershell
& $py -B tools\prepare_render.py "$inputs\wheels" "$inputs\llvm" "$out\gnm_render"
& $py -B tools\portable.py --only desktop --runtime --models --example --render-runtime "$out\gnm_render" --guide-dir "$release" --output "$out\build"
& $py -B tools\build_update.py --build-dir "$out\build" --output "$out\dist"
& $py -B tools\verify_archive.py "$out\dist\GNM-Studio-Windows-x64-App.zip" --extract "$out\app-check"
& $py -B tools\package.py --only desktop --build-dir "$out\build" --output "$out\dist"
& $py -B tools\verify_archive.py "$out\dist\GNM-Studio-Windows-x64.zip" --full --extract "$out\check"
```

`$inputs` 指离线文件根目录。上例的图文手册和演示片来自已审阅的交付目录。搭建基础包可以省略精渲及图文资源，同时省略 `--full`。完整校验会检查独立精渲组件清单、实际文件哈希、额外文件、主模型和各项必需资产。

## 交付检查

制作带快照章节的演示时，另加 `--projects`。在 `--screens` 目录准备使用示例录制的 `28-time.png`、`29-projects.png` 和 `30-named.png`，依次展示 00:10.000、用关键词“对白”搜索以及命名保存窗口。图文手册也会读取这些画面。录制前请检查示例目录与界面，避免带入个人路径和项目。

用 `tools/demo.py --node-output` 指向独立队列的 `host/output/GNM` 目录。当同一轮还测试了变帧率视频，脚本读取 `07_animation.json` 和 `08_resume.json`，按任务记录选择动画、参数和视频。没有任务记录时，请使用只包含一组已核对素材的新目录。多组输出、文件缺失或目录外文件会让构建停止。

用 `verify_archive.py 压缩包路径 --extract 新目录` 复读 ZIP，校验路径、CRC、模型清单、原生库及解压前后内容。完整交付目录可单独执行 `verify_release.py 发行目录` 复核主清单与展开文件清单。若有已知的主清单摘要，用 `--manifest-sha256` 另行核对。两份清单均只核对列出的文件，不会扫描或删除后来创建的用户工程。

把正式桌面 ZIP 解压成单独测试副本，在源码根目录执行 `& '.\work\check\GNM-Studio\runtime\python.exe' -I -B tools\validate_portable.py --all-devices`，将解释器路径改为该副本的路径。支持 SM 12.0 的机器再加 `--tensor`，验证两种 Tensor Core 档位的实际运行。脚本先核对桌面程序、依赖和 FFmpeg 的实际来源，再从源码包读取界面测试。测试采用隐藏的真实控件，确认与文件选择由脚本给出，临时工程放在测试副本的缓存区。仅在同时兼容 CUDA 和 LiteRT WebGPU 时加 `--all-devices`，省略即可运行基础便携回归。请在全新的测试副本中运行，避免沿用工作目录中的个人设置。

## 程序更新与 Windows 关闭回归

`tools/build_update.py` 使用源码中的允许清单，从新建的 `GNM-Studio` 构建目录生成 `gnm-release.json` 和 `GNM-Studio-Windows-x64-App.zip`。完整离线版和 GitHub 制品应使用同一份启动器、源码及说明。不得从运行过的个人工作室目录制作更新包。示例仅供新装，升级不会解压到个人工程目录。版本号须与 GitHub 正式版的 `v主.次.补丁` 匹配，附件名固定。更新器拒绝缺失 SHA-256、目录穿越、额外文件、降级、不同 Python ABI 和依赖锁变动。

`python -B -m unittest discover -s tests -p test_updater.py -v` 在离线临时目录测试模拟下载、排队、撤销、锁、更新确认、恢复与回退。真实发布后可在临时副本里检查 GitHub API 返回的正式版、附件大小与摘要。不要对工作目录降级或篡改清单。`python -B tools/verify_studio_shutdown.py 新目录` 用本机 .NET SDK 在独立 Windows 桌面复验关闭行为，包括提示浮层、模态框、保存确认和连续关闭。

查看 `shutdown.json` 时，对照 `process_window_class`、`process_selected_root` 和 `method`。Windows 输入法辅助窗有时排在工作室之前。探针对照测试程序报告的真实主窗句柄、进程、线程、窗口类和可见状态。只有匹配时才调用 `CloseMainWindow`，否则按复验场景向已核对的 `TkTopLevel` 投递关闭请求。应以主窗关闭回调和进程退出结果判定成功，保留未保存工程的确认流程。

`python -B tools/welcome.py 交付目录` 从已经审阅的中文图文手册和无声演示生成本地开始页，需要 PyAV。演示时长从 MP4 读取。若改变章节顺序，请一并更新页面上的章节提示。报告、清单及配套文件就位后，增加 `--check` 检查页面跳转和演示时长。

## Linux x86_64 CUDA 自检和构建

用户直接使用节点包或源码包中的 `gnmstudio/cuda/linux_x86_64` 即可。以下命令分别检查库加载、可见的显卡、实图与 CPU 对照。最后一行仅供维护者重编译。请从含有 `gnmstudio` 的目录运行。

```bash
python -m gnmstudio.cuda --library-only
python -m gnmstudio.cuda
python -m gnmstudio.cuda --models /path/to/models/gnm --device cuda --compare-cpu
python tools/build_linux_cuda.py --output /path/to/new/linux_x86_64
```

对照不同操作系统的同一素材时，给预测命令加 `--portable-crops`，或使用 `Engine(..., portable_crops=True)`。自动跟踪和后续预测的框对齐到 1/32 像素，等距时取较小的坐标，原始关键点及固定手动框保留原精度。此模式默认关闭，仅缓解反复裁剪放大的小偏差。需要隔离三维预测差异时，对两端传入同一份已保存的跟踪。

重编译使用 NVIDIA CUDA Toolkit 12.8、兼容的 GCC 和 x86_64 用户空间。默认链接构建机的系统库。1.8.0 的 Linux 库使用 Ubuntu 22.04、GCC 11 和 nvcc 12.8.61。构建时加 `--sysroot /path/to/x86_64-conda-linux-gnu/sysroot`，对应 conda-forge 的 `sysroot_linux-64 2.28 h4ee821c_9` 和 `kernel-headers_linux-64 4.18.0 he073ed8_9`，用于降低系统库版本要求。此目录仅在编译时使用。

用 `readelf -W --dyn-syms` 检查符号版本，`cuobjdump -lelf` 检查内核，`cuobjdump -lptx` 检查 FP32 的 PTX。两个 .so 与两份 JSON 清单要作为一组更新，重新运行节点包、源码包和 Manager 包检查。测试时保留原有 Python、PyTorch 和驱动。Linux 版本不需要启动 Studio。若 GPU 不可见，`--library-only` 成功仍不能代表推理通过。
