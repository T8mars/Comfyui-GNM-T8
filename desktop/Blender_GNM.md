# 在 Blender 导入 GNM 表演

长片和变帧率表演可使用 **Alembic**。若希望在 Blender 中继续编辑形态键，请使用 **动画 GLB**。

## Alembic 顶点缓存

1. 在 GNM Studio 中打开视频表演并选定入点与出点。先补齐短缺口，再点击 **输出 → 导出 Alembic 选段 · ABC**。程序直接生成文件并逐样本读回时间、顶点和三角面。取消或核对失败时，本次导出不会发布。导出只需随附的 Windows x64 组件，无需启动或安装 Blender。
2. 保留导出目录中的 `performance.abc`、`replay.json` 和 `manifest.json`。动画由头部顶点构成，包含头姿、位移、眼球和表情对几何的影响。文件不含骨骼、材质、贴图、相机、预览机位变换、背景或声音。预留约每 1,000 帧 215 MB 的磁盘空间，具体大小随姿势和重复帧而变。
3. 在 Blender 的 **输出属性** 设定目标帧率。对照原帧时按 `replay.json` 中的 `fps` 设置，29.97 制式的精确值为 30 除以 1.001。打开 **文件 → 导入 → Alembic (.abc)**，选中缓存，比例保持 1。坐标单位为米，文件内 Y 向上，Blender 默认转换为 Z 向上。对象名为 `GNMHead`，不需要再旋转或缩放。保存 .blend 时请保留缓存及其链接。
4. 起始帧设为 0。按原恒定帧率播放 N 帧时，结束帧为 N−1。变帧率时，原始第 i 个采样对应的 Blender 帧为 `elapsed_s[i] × 场景实际帧率`，允许小数。要播放到末帧保持结束，使用 `ceil(duration_s × 场景实际帧率) − 1` 作为最后一个整帧，计算前可把极接近整数的结果按整数处理。导入器推算的播放范围可能省去末帧保持区间。单帧文件视作静态几何。
5. 在 **修改器 → 网格序列缓存** 中检查顶点插值。实测 Blender 5.3.1 默认关闭，逐帧核对时可保留。需要连续的慢放或变速重采样时可打开。切镜前另加两次短采样来维持旧姿势并及时换到新姿势，开启插值时两次采样之间仍可能存在极短过渡。严格禁止混合的工作请关闭插值或分镜导出。

`replay.json` 的 `first_frame_1based`、`last_frame_1based` 和 `cut_frames_1based` 使用源时间线的帧号，从 1 起算。`elapsed_s` 则从本次选段的 0 秒起算。原帧数为 `frames`，含切镜辅助采样的总数为 `samples`。`verified_samples` 与总数相同表示内置核对通过。预览范围或其他软件强制重采样仍需单独检查。

## 在 Blender 编辑 GLB 形态键

GNM Studio 导出的静态网格、贴图 GLB 和普通整数帧率场景可以使用 Blender 自带的 glTF 2.0 导入。使用 29.97、23.976 等分数帧率编辑动画时，建议用同目录下的 `Blender_GNM.py`。它调用 Blender 的 glTF 导入器，检查本次新导入的形态键时间。

### 操作步骤

1. 在 GNM Studio 选择表演区间，导出 **动画 GLB**。该工具适用于 2 至 4096 帧的 GNM 头部变形动画。
2. 打开 Blender，切换至对象模式。在 **输出属性** 中选好当前项目的帧率。需要逐帧对应时，使用和源表演相同的帧率。
3. 打开 **脚本** 工作区，在文本编辑器中选择 **文本 → 打开**，找到本包的 `desktop/Blender_GNM.py`，单击 **运行脚本**。选择可信的 GNM 动画 GLB 文件并确认导入。无需安装扩展，也无需开启自动执行 Python 脚本。
4. 在大纲视图中找到新导入的 **GNM Head**。动画从场景第 0 帧开始。若要播放整个区间，请自行设置播放起止帧。例子中 150 帧、10 fps 的表演，在相同帧率场景可将范围设为 0 至 149。导入器会保留原来的选择、播放范围和场景帧率。

### 时间校准与重复导入

Blender 5.3.1 的形态键导入在某些分数帧率场景下会让动画逐渐滞后。工具按 GLB 中的秒数和当前场景的实际帧率核对每条曲线。只有识别出已复现的时间偏差才会校准。已经正确的时间将保持原样。若检测到其他时间基准，请根据提示核对新对象。

脚本不改写原 GLB 或已有对象的动作。为识别重复文件，脚本在新对象上记录文件内容的 SHA-256 摘要。同一场景再次导入同一文件时，默认保留已有对象。需要独立副本时，可在文件选择窗口勾选 **允许再次导入**。先前通过普通 glTF 导入器载入的对象没有此摘要。

多镜头片段使用阶梯插值，切镜与镜头内相邻帧之间均保持上一帧。单镜头使用线性插值。长片包含大量形态键，实际编辑时建议分镜头导出。工具已通过 Blender 5.3.1 后台导入回读，其他版本请先用短片段检查。

## 开发者离线复核

桌面包中的 `desktop/alembic` 含 `writer.cpp`、`gnm_alembic.dll`、`runtime.json` 及两份上游许可证。组件静态链接 Ogawa 格式的 Alembic 库和 Imath，加载前核对本地 SHA-256 及 ABI。源码包中的 `tools/build_alembic.py` 不会联网下载文件。使用已备妥的 VS 2022 x64 C++ 工具、CMake 3.29 或更新版本、Ninja 和项目 Python 3.12 环境。将下列原始源代码归档按表中文件名放在同一文件夹。

| 上游源代码归档 | SHA-256 |
| --- | --- |
| [alembic-1.8.13.tar.gz](https://codeload.github.com/alembic/alembic/tar.gz/refs/tags/1.8.13) | `cbef011ec3db5f5a003bde073660a34f245178a235d2c459d1bc302c1553eea7` |
| [Imath-3.2.3.tar.gz](https://codeload.github.com/AcademySoftwareFoundation/Imath/tar.gz/refs/tags/v3.2.3) | `e10c12b3f21f45bf08e09d4215d9c7691368d747beebd840de0b6fefed2df9f8` |

在源码根目录运行。用新的输出目录，脚本不会覆盖发行组件。重新构建的 DLL 可能因工具链与构建路径而有不同的摘要，应以生成的配套清单为准。最后一条命令使用本机可信的 Blender 做验证，按安装位置替换绝对路径。验证会为每帧保存独立的参考几何，6,000 帧扩展验证建议留出至少 5 GB。

```powershell
python tools/build_alembic.py --archives .\upstream --output .\build-test --jobs 6
python -m pytest tests/test_alembic.py
python tools/validate_alembic.py --out .\abc-check --long 6000 --blender "D:\Blender\blender.exe"
```
