# GNM Studio · 组件来源与改动

本项目为独立的本地创作工具。各发行包仅包含其实际使用的组件。GNM 模型清单和 SHA-256 见 `gnmstudio/assets.json`，OpenCV 辅助权重见 `gnmstudio/aux_assets.py`。

**By:T8star**　[项目](https://github.com/T8mars/Comfyui-GNM-T8) · [模型镜像与逐项来源](https://huggingface.co/t8star/GNM-Comfy)

GitHub 提供程序、原生节点和源码，不附带模型权重、Python 解释器、FFmpeg 可执行文件或独立精渲环境。以下运行环境说明仅适用于包含相应组件的本地完整离线版。模型镜像采用上游原始文件，仅调整存放路径。各模型、第三方程序和库的权利归各自权利人所有。

## GNM 与样例

- Google LLC，GNM Team，[Google GNM](https://github.com/google/GNM/tree/69a73d4e70c0daacdb2af9e71cc8e52260868781)，Apache License 2.0。保留部分运行模块、表情转换代码与拟合顶点分组。改为包内相对导入，增加 Windows 中文路径适配、OpenXR 反向表情控制支持、精修路由类型的静态解析和可选的精修步骤编译缓存适配，排除上游演示界面、笔记本与非必要后端。对应许可证和声明位于 `gnmstudio/_google/LICENSE`、`gnmstudio/_google/NOTICE.txt`。筛选脚本为源码包内的 `tools/vendor.py`。
- 权重来源为 [GNM v4 形状](https://huggingface.co/google/gnm-v4/tree/8d61589a34a9d2edbaf29a36bf280421f3aab632)、[GLR v4](https://huggingface.co/google/glr-v4/tree/e7139c988ea7c1c6f0fc481fc0a5d7198f0f217a)、[GMR v4](https://huggingface.co/google/gmr-v4/tree/d035e2875e132e7b82924862c5e05974b041364c) 与 [GNM Expression Mapper v4](https://huggingface.co/google/gnm-expression-mapper-v4/tree/90363294a9c1d3cefc2e983c6ab9e75ae34d178f)。GNM 系列模型使用 Apache License 2.0。镜像表 `gnmstudio/mirror_v4.npy` 由 v4 头部表情基及镜像顶点对应关系计算，是近似的对称映射。顶点查找表 `gnmstudio/mirror_vertices.npy` 由同一头部模型的左右对应关系导出，制作步骤在 `tools/mirror.py`。
- First-Take 示例与演示片使用 Google GNM 仓库[合成示例](https://github.com/google/GNM/blob/69a73d4e70c0daacdb2af9e71cc8e52260868781/gnm/prediction/fitter/sample_data/README.md)中的人像和视频。裁剪拼接、角色参数、几何渲染、三画面对照和排版由本项目完成。配套练习素材包含左右并置的换位示例及添加的测试音轨，详见相应示例目录中的 CREDITS.txt。

## 辅助组件

**原生扩展使用与再分发**　Windows x64 的 `gnm_cuda.dll` 和 `gnm_tensor.dll` 与 Linux x86_64 的 `gnm_cuda.so` 和 `gnm_tensor.so` 为本项目的可选计算扩展。内含的 NVIDIA 运行库部分只供随附应用访问。不得提取后作为独立 SDK 分发，不得删除权利声明或变更 NVIDIA 组件的许可。使用及再分发应遵守随附 `gnmstudio/cuda/EULA-NVIDIA.txt` 及适用的 [CUDA Toolkit 12.8 协议和补充条款](https://docs.nvidia.com/cuda/archive/12.8.0/eula/index.html)，包括第 1.1.2、1.2、2.1、2.2 节及附件 2.6。显卡驱动及开发工具需另行取得。第三方厂商名称仅用来说明来源和兼容性。

- [OpenCV YuNet](https://huggingface.co/opencv/face_detection_yunet/tree/3cc26e7f1014a5ee5d74a42acee58bafc9d0a310) 用于检查多人场景。Copyright © 2020 Shiqi Yu，MIT。许可文本位于 `gnmstudio/yunet`。完整离线包与共享模型库使用相同相对路径，模型放入 `opencv/yunet`。
- Windows GPU 实验路径使用 [Microsoft.Direct3D.DXC 1.10.2611.19](https://www.nuget.org/packages/Microsoft.Direct3D.DXC/1.10.2611.19) 的 x64 dxcompiler.dll 和 dxil.dll。按该版本的上游许可表，两个库适用 `LICENSE-LLVM.txt`。再分发时保留版权、条件及免责声明。`gnmstudio/dxc` 同时保留上游附带的 `LICENSE-MS.txt`。
- **SM 12.0 扩展** 的混合精度投影、融合的 FP32 归一化和转置、构建与核验逻辑见 `gnmstudio/cuda/tensor_kernels.cu`、`gnmstudio/cuda/exact_ops.cuh`、`gnmstudio/cuda/tensor.py` 和 `tools/build_tensor.py`。Windows x64 库 `gnm_tensor.dll` 使用相同的 NVIDIA 运行时许可。该库与基础 `gnm_cuda.dll` 的接口及摘要配对，Studio 和节点各自加载随包副本。混合精度与逐帧核验是可选路径。
- **CUDA · 精确预测** 的 GMR 及固定框大 GLR 的 FP32 实现、模型读取和构建工具见 `gnmstudio/cuda` 和 `tools/build_cuda.py`。Linux 构建脚本为 `tools/build_linux_cuda.py`。两种平台的计算库均静态链接 CUDA 12.8 运行时，许可文本见 `gnmstudio/cuda/EULA-NVIDIA.txt`。运行时需要兼容的 NVIDIA 显卡与驱动。两种 GMR 相机输入各有独立计算图，共享模型权重与串行复用的工作区。小型 GLR 的前 73 个算子另外实现了 CUDA FP32 编码，经本机三组对照后使用。后续运算由 LiteRT CPU 完成，拆分仅发生在内存中。原模型文件保持不变。
- 桌面端的全身动作使用 [OpenCV Zoo 的 MediaPipe 系列模型](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models)。两份 ONNX 的校验值、用途说明和 Apache License 2.0 见 `desktop/body_assets`，外部模型可放入 `opencv/body_assets`。运动示例由 `tools/body_example.py` 在本地生成。
- 桌面端的几何缓存写入库使用 [Alembic 1.8.13](https://github.com/alembic/alembic) 与 [Imath 3.2.3](https://github.com/AcademySoftwareFoundation/Imath)。构建步骤见 `tools/build_alembic.py`。源码、许可证与二进制指纹在 `desktop/alembic`。
- 桌面端的离线精渲采用 [Mitsuba 3.10.0](https://pypi.org/project/mitsuba/3.10.0/)、[Dr.Jit 1.6.0](https://pypi.org/project/drjit/1.6.0/) 和 [nanobind-backend 1.0.0](https://pypi.org/project/nanobind-backend/1.0.0/)。LLVM CPU 路径附带来自 conda-forge 的 [libllvm-c20](https://anaconda.org/conda-forge/libllvm-c20/files)、[zstd](https://anaconda.org/conda-forge/zstd/files) 和 [libzlib](https://anaconda.org/conda-forge/libzlib/files)。对应声明随整合包内 `runtime/gnm_render` 提供。精渲组件仅在桌面精渲任务期间使用。
- `gnmstudio/fit_video.py` 使用 v4 表情基和各空间约束的索引构建视频精修加速路径。保留完整求解器，由用户选择。`desktop/Blender_GNM.py` 为可在 Blender 内运行的本地导入辅助脚本。发行包未附带 Blender 或 Cubism SDK。
- 本地桌面离线整合包内置 [CPython 3.12.10](https://www.python.org/downloads/release/python-31210/)、Tcl/Tk、LiteRT、NumPy、SciPy、OpenCV、JAX、Numba、PyAV 等。版本见 `requirements-lock.txt`。Python 许可文本位于 `runtime/LICENSE.txt`，各包所附声明见 `runtime/Lib/site-packages` 及相应的 .dist-info 目录。
- 本地桌面离线包使用本机的 FFmpeg 作为独立命令行程序，版本 N-102545-g59032494e8。Copyright © 2000–2021 the FFmpeg developers。[对应上游源码版本](https://github.com/FFmpeg/FFmpeg/tree/59032494e8)。可执行 `bin\ffmpeg.exe -buildconf` 查看构建选项，`bin\ffmpeg.exe -L` 查看许可提示。GPL 第 3 版文本见桌面包中的 COPYING-FFmpeg.txt。
- 全身动作中的关节恢复、基于骨段的相对深度与焦距估计、背景运动补偿和编辑器由本项目实现。人体观测沿用随附检测和姿态模型的已有输出。相机补偿用 OpenCV 稀疏光流和跨背景特征的一致性拟合，运行期间不向外部服务提交视频。
- ComfyUI 插件由宿主直接导入，可选用上述 CUDA 组件，不附带 ComfyUI、PyTorch 或完整的 CUDA 开发工具包。对照测试使用 [ComfyUI 76392d8](https://github.com/Comfy-Org/ComfyUI/tree/76392d81864de0f0c19ad147db0d801ae21c89f0)。

本地完整离线包限本地使用。若另行分发，请分别核对模型、依赖、二进制与示例的许可和对应源码要求。Cubism 的测试模型、应用程序和 SDK 均不随本项目分发。
