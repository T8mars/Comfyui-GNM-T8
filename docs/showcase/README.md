# ComfyUI_GNM · 8 套工作流效果图

**By:T8star**　[节点速览 MP4 · 27 秒](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/docs/showcase/comfyui-workflows.mp4) · [完整演示 MP4 · 2 分 19 秒](https://github.com/T8mars/Comfyui-GNM-T8/releases/download/v1.8.0/GNM-Demo.mp4) · [节点安装说明](https://github.com/T8mars/Comfyui-GNM-T8/blob/main/ComfyUI_GNM/README.md) · [练习素材](https://github.com/T8mars/Comfyui-GNM-T8/tree/main/examples/Workflow-Media/%E7%B4%A0%E6%9D%90)

**把效果图当工作流打开。** 安装节点并配置模型后，点击下方图片或「PNG 原图」，将原始 `.png` 文件保存到本地，再拖到 ComfyUI 画布。图片里保存了节点、参数与连线。输入照片和视频要在加载节点重新选择。

初次体验可直接选 **01** 做单图，或用 **05** 处理视频。时间标记对应 27 秒速览。截图和经过转码的图片可能丢失工作流，遇到这种情况可改用同一栏里的 JSON。

## 照片与表演

| 01　单图重建　·　00:00 | 02　表演迁移　·　00:04 |
| --- | --- |
| [![照片、关键点、深度和遮罩](01_Portrait.png)](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/docs/showcase/01_Portrait.png) | [![角色照片、视频原片和白模](02_Performance.png)](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/docs/showcase/02_Performance.png) |
| 加载 `portrait.png`，检查关键点和深度，保存角色卡。 | 先运行 **01**，再加载 `performance.mp4`。默认取前 3 秒。 |
| [PNG 原图](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/docs/showcase/01_Portrait.png) · [JSON](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/example_workflows/01_Portrait.json) | [PNG 原图](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/docs/showcase/02_Performance.png) · [JSON](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/example_workflows/02_Performance.json) |

## 网格与表情

| 03　静态网格　·　00:07 | 04　OpenXR 曲线　·　00:10 |
| --- | --- |
| [![实际导出 GLB 的斜视、线框和侧视画面](03_Mesh.png)](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/docs/showcase/03_Mesh.png) | [![角色表演与张口、左上眼睑抬起、左侧酒窝三条曲线](04_OpenXR.png)](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/docs/showcase/04_OpenXR.png) |
| 先运行 **01**，用 `@role` 读取角色卡，导出静态 GLB。 | 紧接 **02** 运行。确认 `@latest` 指向表演，导出 68 路 JSON 和 CSV。 |
| [PNG 原图](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/docs/showcase/03_Mesh.png) · [JSON](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/example_workflows/03_Mesh.json) | [PNG 原图](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/docs/showcase/04_OpenXR.png) · [JSON](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/example_workflows/04_OpenXR.json) |

## 视频与切镜

| 05　视频控制图　·　00:13 | 06　双人切镜修正　·　00:16 |
| --- | --- |
| [![视频原片、白模及深度输出](05_LongVideo.png)](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/docs/showcase/05_LongVideo.png) | [![切镜后选中右侧人脸，预览白模叠加](06_RepairShot.png)](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/docs/showcase/06_RepairShot.png) |
| 选 `performance.mp4`。默认输出前 3 秒白模，改为 `depth` 可生成深度视频。 | 选择原尺寸 `dual.mp4`，比较切镜前后的目标。后 5 帧改为右侧人物。 |
| [PNG 原图](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/docs/showcase/05_LongVideo.png) · [JSON](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/example_workflows/05_LongVideo.json) | [PNG 原图](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/docs/showcase/06_RepairShot.png) · [JSON](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/example_workflows/06_RepairShot.json) |

## 动画与再编辑

| 07　动画交付　·　00:20 | 08　恢复与再编辑　·　00:23 |
| --- | --- |
| [![GLB 逐帧回放和 Live2D 参数曲线](07_Animation.png)](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/docs/showcase/07_Animation.png) | [![原片、原三维表演和修改后的叠加预览](08_ResumeTake.png)](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/docs/showcase/08_ResumeTake.png) |
| 选 `performance.mp4`，同时保存动画 GLB、Live2D 动作和表演参数。 | 先运行 **07**，重新选择同一个完整视频，读取 `@animation` 后调整微笑。 |
| [PNG 原图](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/docs/showcase/07_Animation.png) · [JSON](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/example_workflows/07_Animation.json) | [PNG 原图](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/docs/showcase/08_ResumeTake.png) · [JSON](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/example_workflows/08_ResumeTake.json) |

## 05 的视频与模型分别接到哪里

[![05 LongVideo 完整连线图，蓝线为视频，绿线为模型，粉线为三维参数，紫线为报告与路径](05_Wiring.png)](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/docs/showcase/05_Wiring.png)

[这张连线图也能导入 ComfyUI](https://raw.githubusercontent.com/T8mars/Comfyui-GNM-T8/main/docs/showcase/05_Wiring.png)。它和上面的 05 效果图包含同一套工作流。视频选段同时送入 Analyze Video 和 Render Video，分析得到的参数同时送入 Save Take 和 Render Video。需要处理到片尾时，将选段的 `duration` 改为 `0`。

## 关于示例

- 图中数值和画面取自 1.8.0 的本地队列输出。03 展示同一份静态网格的不同视角。04 从 68 路 OpenXR 系数中选取 3 路。05 将白模与深度两次输出并排展示，一次排队按所选图层输出。
- 07 的左图由动画 GLB 逐帧渲染，右图读取 Live2D 动作文件的 3 条曲线。实际 Live2D 形象取决于目标模型和参数映射。08 截取原片第 5 至 24 帧，帧号从 0 开始。
- 练习包使用 Google LLC、GNM Team 的合成人像及衍生视频。人像定位、跟踪、网格渲染、曲线图、字幕和剪辑由本项目在本地完成。详见 [素材来源及修改记录](../../examples/Workflow-Media/素材/CREDITS.txt)、[Apache 2.0 许可](../../examples/Workflow-Media/素材/LICENSE.txt) 和 [第三方声明](../../NOTICE.md)。

[返回项目首页](../../README.md) · [桌面版手册](../../desktop/README.md) · [工作流 JSON 目录](../../example_workflows)
