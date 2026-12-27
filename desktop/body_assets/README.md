# 全身动作的离线组件

从 1.6 起，完整离线包将两份 ONNX 权重保存在 `models/opencv/body_assets`，本目录保留许可和说明，公开源码与无模型包按需加载。两个文件与 Google GNM v4 的 Body 形状模型分开加载。它们只用于桌面端「身体摆姿 → 视频动作」中的单人关键点分析。程序先核对内置 SHA-256，再用 OpenCV DNN 在本机 CPU 上推理。分析过程只读取本机文件。

原始文件来自 [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models) 的 MediaPipe Pose 转换模型，分发时保持原文件内容。两份模型采用 [Apache License 2.0](LICENSE)。模型卡可查看 [人物检测](https://huggingface.co/opencv/person_detection_mediapipe) 和 [姿态估计](https://huggingface.co/opencv/pose_estimation_mediapipe)。顾及英文、空格、中文路径的兼容性，程序直接将经过校验的字节交给推理器。

| 原始文件 | SHA-256 |
| --- | --- |
| person_detection_mediapipe_2023mar.onnx | `47fd5599d6fa17608f03e0eb0ae230baa6e597d7e8a2c8199fe00abea55a701f` |
| pose_estimation_mediapipe_2023mar.onnx | `9d89c599319a18fb7d2e28451a883476164543182bafca5f09eb2cf767ed2f3f` |

## 复用已有模型

将两份文件按原名放入所选 GNM 模型根目录下的 `opencv/body_assets/`。也可将环境变量 `GNM_AUX_DIR` 指向现有整合包的根目录、原 `desktop/body_assets` 或共享 `opencv` 目录。分析时依次检查模型根目录、该变量和原随包位置。校验正确的权重无需重复下载。

没有现成文件时，可在 Studio 设置里选择身体模型并主动下载，或在项目根目录使用以下命令单独补齐两份动作权重。按实际情况替换解释器和模型路径。

```powershell
python -I -B -X utf8 .\gnmstudio\aux_assets.py --models .\models --pack body_capture --download
```

去掉 `--download` 只检查，不联网。默认使用 [模型镜像](https://huggingface.co/t8star/GNM-Comfy)，末尾加 `--source upstream` 可指定 OpenCV 原始来源。若校验失败，先保留旧文件并选择另一个目录，或从已有离线包恢复正确文件。手动摆姿、姿势导入导出和已保存的动作 NPZ 不依赖这两份权重。

GNM Studio 为这些输出另行实现了单人视频跟踪、局部骨骼旋转和蒙皮导出。并非 Google GNM 自带的身体反解模型。
