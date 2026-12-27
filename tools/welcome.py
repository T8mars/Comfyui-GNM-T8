"""Build the shared, offline release index from the reviewed guide and demo."""
from __future__ import annotations

import argparse
from html import escape
from pathlib import Path
import re
from urllib.parse import unquote

CSS="""
:root{color-scheme:light;--bg:#fffafd;--line:#dbe2ec;--box:#ffffff;--text:#0f172a;--sub:#475569;--accent:#be185d}
*{box-sizing:border-box}
body{background:var(--bg);color:var(--text);margin:0;font:16px/1.75 "Microsoft YaHei UI","Segoe UI",sans-serif;font-variant-numeric:tabular-nums}
header{border-bottom:1px solid var(--line);background:#ffedf3}
.wrap{width:min(1280px,92%);margin:auto}
.bar,.logo,.links,footer,.heading,nav{display:flex;align-items:center;flex-wrap:wrap}
.bar,.heading,footer{justify-content:space-between;gap:16px}
.bar{padding:19px 0}.logo{font-size:24px;line-height:1;font-weight:750;gap:10px}
.logo b{font-size:14px;letter-spacing:.08em;color:var(--accent)}
.logo small{font-size:13px;color:var(--sub);font-weight:450;margin-left:6px;border-left:1px solid var(--line);padding-left:14px}
nav{gap:24px;font-size:15px}nav a{color:var(--sub)}
a{color:var(--accent);text-decoration:none}a:hover{text-decoration:underline}a:focus-visible,video:focus-visible{outline:3px solid #3156c8;outline-offset:5px}
p,h1,h2,h3{margin:0}
h1{font-size:clamp(30px,3.35vw,51px);line-height:1.34;letter-spacing:.01em;margin:16px 0}
h2{font-size:26px;line-height:1.5}h3{font-size:19px}
p,li,small,footer{color:var(--sub)}small,footer{font-size:14px}
main{padding:34px 0 22px}section{scroll-margin-top:22px}
.hero{display:grid;grid-template-columns:minmax(0,.86fr) minmax(0,1.14fr);gap:4%;padding:clamp(22px,3.1vw,44px);background:linear-gradient(110deg,#ffedf3,#f2f5ff 62%);border:1px solid #f7d2e1;border-radius:18px;align-items:center}
.eyebrow{font-size:14px;letter-spacing:.08em;color:var(--accent)}
.links{gap:11px;margin-top:22px}
.button{display:inline-block;line-height:1.6;padding:10px 18px;border-radius:8px;border:1px solid #de94af;color:var(--text);font-weight:600}
.button:hover{background:#fce7f3;text-decoration:none}
.primary{background:var(--accent);color:#ffffff;border-color:var(--accent)}.primary:hover{background:#9d174d}
figure{margin:0}video{display:block;width:100%;aspect-ratio:16/9;background:#ffffff;border:1px solid #e7ced8;border-radius:10px}
figcaption{display:flex;justify-content:space-between;gap:12px;align-items:start;flex-wrap:wrap;font-size:13px;color:var(--sub);margin-top:11px}
.pair,.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px;margin-top:20px}
article,.panel{background:var(--box);border:1px solid var(--line);border-radius:13px;padding:clamp(18px,2.1vw,30px)}
article{display:flex;flex-direction:column}
article h2{margin:6px 0 14px}
ol{padding-left:1.45em;margin:0 0 20px}li{padding-left:5px}li::marker{color:var(--accent)}li+li{margin-top:9px}
strong{color:#0f172a}code,kbd{color:#9d174d;font-family:Consolas,"Microsoft YaHei UI",monospace;font-size:.94em;overflow-wrap:anywhere}
kbd{border:1px solid #cbd5e1;border-bottom-width:2px;border-radius:4px;padding:1px 6px}
.short{margin-top:auto;border-top:1px solid var(--line);padding-top:17px;display:flex;flex-wrap:wrap;gap:8px 23px}
.heading{margin:42px 0 17px}.grid{grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}
.card{border:1px solid var(--line);border-radius:10px;padding:18px 20px;display:block;background:#ffffff;overflow-wrap:anywhere}
.card:hover{border-color:#fb7299;background:#fdf2f8;text-decoration:none}
.card p{font-size:15px;margin-top:8px}
.panel{margin-top:24px}
.panel h3{color:#9d174d;margin-bottom:7px}
.panel p+p{margin-top:9px}
footer{border-top:1px solid var(--line);padding:23px 0 40px;margin-top:12px}
@media(max-width:930px){.hero,.pair{grid-template-columns:1fr;gap:22px}.grid{grid-template-columns:repeat(2,minmax(0,1fr))}nav{gap:14px}.hero h1 br{display:none}}
@media(max-width:575px){.grid{grid-template-columns:1fr}.bar{padding:18px 0}main{padding-top:18px}nav{font-size:14px;gap:10px 16px}.heading{margin-top:26px}h2{font-size:22px}.button{font-size:15px;padding:8px 13px}figcaption{gap:5px}.logo small{font-size:12px}}
@media(max-width:420px){.hero h1 br{display:initial}.hero h1{font-size:clamp(26px,8vw,32px)}}
#workflow-help{overflow-wrap:anywhere}
#workflow-help h2{font-size:23px;margin-bottom:4px}
#workflow-help details{border-top:1px solid #ecdfe5;margin-top:12px}
#workflow-help summary{cursor:pointer;font-weight:675;min-height:46px;padding:12px 6px 3px;color:#371526}
#workflow-help summary span{color:var(--accent);display:inline-block;min-width:6.1em;margin-left:.5em}
#workflow-help summary:hover{color:var(--accent)}
#workflow-help summary:focus-visible{outline:3px solid #3156c8;outline-offset:3px}
#workflow-help details[open] summary{color:var(--accent)}
#workflow-help details div{margin:8px 0 16px;padding:10px 18px 15px;background:#fff6fa;border-radius:10px}
#workflow-help details div a{font-size:14px;display:inline-block;padding-block:6px}
#workflow-help li+li{margin-top:7px}
#workflow-help ol{padding-left:1.4em}
#workflow-help code{color:#84244c;user-select:all}
@media(max-width:575px){#workflow-help summary span{min-width:0;margin-inline:.3em .55em}
#workflow-help details div{padding-inline:12px}}
"""

IMPORT_HELP="""<section class="panel" id="workflow-help">
<h2>在其他软件继续编辑</h2><p>选择导出的文件类型，展开导入方法和常见问题。脚本路径从 <code>GNM-Studio</code> 起算。<a href="GNM-Studio/desktop/">打开脚本目录</a></p>
<details><summary><span>Blender</span>头部动画 GLB 与形态键</summary>
<div><ol><li>在 GNM Studio 的输出面板导出 2 至 4,096 帧的动画 GLB。只需静态网格时可以直接使用 Blender 的 glTF 导入器。</li>
<li>进入 Blender 对象模式，先在输出属性中设置场景帧率。分数帧率尤其要注意时间偏差，29.97 制式用 30 ÷ 1.001。</li>
<li>在脚本工作区的文本编辑器中选择「文本 → 打开」，找到 <code>desktop/Blender_GNM.py</code>。点「运行脚本」，选择可信的 GNM 动画 GLB。无需开启自动执行。</li>
<li>找到新对象 <strong>GNM Head</strong>。播放范围从第 0 帧起，示例 150 帧、10 fps 在同帧率场景播放至第 149 帧。用第 100 帧检查切镜。</li></ol>
<a href="GNM-Studio/desktop/Blender_GNM.md">头部动画技术说明（Markdown）</a></div></details>
<details><summary><span>Blender</span>身体动画 GLB 与骨骼</summary>
<div><ol><li>从「身体摆姿 → 视频动作」导出动画 GLB。需要继续编辑时，另外保存完整动作 NPZ 和自己的贴图。</li>
<li>在 Blender 对象模式下调好场景帧率。在脚本工作区的文本编辑器中打开 <code>desktop/body_blender.py</code>，点「运行脚本」，选择身体动画 GLB。只使用本地可信的文件。</li>
<li>在材质预览中检查运动服。24 fps 的内置练习片播放第 0 至 95 帧，第 96 帧是末尾的保持键。想导入第二份时才勾选「允许再次导入」。</li></ol>
<p><strong>末尾越播越偏</strong>　Blender 5.3.1 直接导入 29.97 制式的 540 帧测试片时，末键偏了约 1.08 帧。按上面的步骤导入同一文件后，偏差小于 0.00004 帧。</p>
<a href="GNM-Studio/desktop/BODY.md">全身动作与贴图说明（Markdown）</a></div></details>
<details><summary><span>Alembic</span>长片的头部顶点缓存</summary>
<div><ol><li>选择「导出 Alembic 选段 · ABC」。将 <code>performance.abc</code>、<code>replay.json</code> 和 <code>manifest.json</code> 放在一起。</li>
<li>在 Blender 设好场景帧率，选择「文件 → 导入 → Alembic」，保持比例 1，时间从 0 开始。缓存含顶点动画，声音和材质需要另行处理。</li>
<li>变帧率片请按 <code>elapsed_s</code> 乘场景实际帧率来定位。若要避免切镜混合，请关闭网格序列缓存的顶点插值，或按镜头分别导出。另存场景后保留缓存链接。</li></ol>
<a href="GNM-Studio/desktop/Blender_GNM.md">时间与单位说明（Markdown）</a></div></details>
<details><summary><span>Cubism</span>Live2D 动作、闭眼与时钟</summary>
<div><ol><li>先保存角色的模型文件，拖到动画场景中。右键<strong>模型轨道</strong>加载 <code>.motion3.json</code>。检查参数 ID、角度方向、嘴部和左右眼。</li>
<li>只播开头时，核对场景帧率，移到最后一个关键帧。用 Shift+N 设轨道末端，快捷键受输入法影响时从「动画 → 轨道」设置。再把工作区右端拖至同一帧。</li>
<li>Viewer 需要角色自己的 <code>.model3.json</code>、模型和贴图等资源。长片接入程序时可用时钟表和分段索引。普通播放器不会自动读取 CSV。</li></ol>
<a href="GNM-Studio/desktop/Live2D_Clock.md">时钟接入说明（Markdown）</a></div></details>
</section>"""


def demo_duration(movie):
    import av
    with av.open(str(movie), format="mp4") as media:
        if len(media.streams.video) != 1 or media.streams.audio:
            raise ValueError("Expected one silent demo video")
        video = media.streams.video[0]
        if not video.duration or not video.time_base:
            raise ValueError("Missing demo duration")
        duration = round(video.duration * video.time_base)
        if duration <= 101:
            raise ValueError("Demo ends before the node workflow chapter")
        return duration


def build(folder):
    seconds = demo_duration(folder / "GNM-Demo.mp4")
    manual=(folder/'中文使用说明.html').read_text('utf8')
    anchors={name:anchor for anchor,name in re.findall(r'<a class="(?:main|sub)" href="#([^"]+)">([^<]+)',manual)}
    covers=re.findall(r'<img data-scene="03-compare"[^>]*src="(data:image/png;base64,[a-zA-Z0-9+/=]+)"',manual)
    if len(covers)!=1:
        raise ValueError("请先用本版 tools/manual.py 生成含分屏对照的图文手册")
    poster=covers[0]
    def guide(title,label,style=''):
        return f'<a class="{style}" href="中文使用说明.html#{anchors[title]}">{escape(label)}</a>'
    def card(title,name,intro):
        return f'<a class="card" href="中文使用说明.html#{anchors[title]}"><h3>{name}</h3><p>{intro}</p></a>'
    shortcuts=''.join(card(*values) for values in (
        ('做一张角色卡','保存角色头型','选择同一个人的照片，剔除模糊画面，重算后另存角色。'),
        ('从视频提取动作','把动作交给另一个角色','先分析视频，再载入角色卡，检查眼神和头部姿态。'),
        ('修正一个镜头','两人换位后跟错了人','按 Ctrl+B 核对切点，重新框选后用 Ctrl+R 修正当前镜头。'),
        ('选择定位和精修方式','复核五官与精修','比较小模型与大模型观察点，决定是否启用视频精修加速。'),
        ('交给其他软件','导出动画和控制图','选择深度、法线、白模、网格、表情曲线或动画文件。'),
        ('逐帧质检和单镜头精修','定位需要精修的帧','在误差图中检查定位，单独重算当前镜头，保留其他片段。'),
        ('检查前后位移和遮挡','让全身角色动起来','试用变焦和遮挡样例，检查纵深和关节，保存动作或导出动画 GLB。'),
        ('用 Mitsuba 渲染头部','输出带光照的画面','选择材质和采样数，导出透明图、线性 EXR 或视频。'),
        ('软件更新与回退','选择更新方式','手动检查、仅提醒或自动下载。保存工作后重启安装，保留工程和模型。')))
    html=f"""<!doctype html>
<html lang="zh-CN"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; media-src 'self' file:; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>GNM Studio 1.7.0 · 开始使用</title><style>{CSS}</style></head>
<body><header><div class="wrap bar"><div class="logo">GNM <b>STUDIO</b><small>1.7.0　/　By:T8star</small></div>
<nav aria-label="快速入口"><a href="#products">安装与启动</a><a href="中文使用说明.html">图文手册</a><a href="#workflow-help">导入动画</a><a href="性能及验收报告.html">性能与验收</a>{guide('常见问题','常见问题')}</nav>
</div></header>
<main class="wrap">
<section class="hero"><div><div class="eyebrow">本地三维头部与表情动画</div>
<h1>从一段表演<br>开始创作</h1>
<p>用自带的双镜头示例，给同一段动作换上两种头型。拖动分隔线查看贴合度，再调整表情、视线与镜头。</p>
<div class="links">{guide('先看一段做好的表演','跟着示例操作','button primary')}<a class="button" href="示例工作流/">八套工作流</a></div></div>
<figure><video controls playsinline poster="{poster}" preload="none" src="GNM-Demo.mp4" aria-label="{seconds} 秒功能演示，无声"></video>
<figcaption><a href="GNM-Demo.mp4">单独打开演示 · {seconds // 60} 分 {seconds % 60:02d} 秒 · 无声</a><span>37 秒看双人修正　101 秒看节点　119 秒看快照</span></figcaption></figure>
</section>
<section class="pair" id="products">
<article><div class="eyebrow">独立桌面版　·　含本地模型</div><h2>GNM Studio</h2>
<ol><li>打开 <code>GNM-Studio</code> 文件夹，双击 <strong>GNM-Studio.exe</strong>。如果手中只有 ZIP，请先完整解压。</li>
<li>点击<strong>打开示例</strong>，按 <kbd>C</kbd> 对比原图和白模，按 <kbd>[</kbd> 或 <kbd>]</kbd> 切换镜头。</li>
<li>默认使用 CPU。在<strong>模型与设置</strong>中点击<strong>本机测速</strong>，核对表情误差后选择设备并保存。</li></ol>
<div class="short"><a href="GNM-Studio/">程序文件夹</a>{guide('在自己的电脑上测速','选择加速设备')}{guide('核对 Tensor Core 精度','Tensor Core 核验')}</div></article>
<article><div class="eyebrow">原生节点　·　使用宿主解释器</div><h2>ComfyUI_GNM</h2>
<ol><li>在 Manager 搜索 <code>gnm-t8</code>（发布者 <code>t8star</code>），或将 <code>ComfyUI_GNM</code> 放进 <code>custom_nodes</code>。两种方式只选一种。</li>
<li>配置模型根目录，重启宿主。可共用桌面权重，无需启动桌面版。</li>
<li>将 <code>01_Portrait.json</code> 拖入画布，选择示例素材 <code>portrait.png</code>，排队生成角色卡。</li></ol>
<div class="short">{guide('ComfyUI 节点','节点安装')}<a href="示例工作流/练习说明.txt">练习步骤</a><a href="示例工作流/素材/">练习素材</a></div></article>
</section>
<div class="heading"><h2>按任务查阅</h2><a href="中文使用说明.html">全部操作说明 →</a></div>
<div class="grid">{shortcuts}</div>
{IMPORT_HELP}
<section class="panel"><h3>确认版本与完整性</h3>
<p>本地完整版 <code>GNM-Studio-Windows-x64.zip</code> 含独立环境和模型。GitHub 程序版 <code>GNM-Studio-Windows-x64-App.zip</code>、<code>ComfyUI_GNM.zip</code> 和 <code>GNM-Studio-Source.zip</code> 均不带模型和 Python 运行环境。</p>
<p>桌面按 <strong>F1 → 软件更新</strong> 可开启自动更新。点 <strong>By:T8star</strong> 可查看和复制资源链接。请保留个人工程和原始素材。</p>
<p>可在当前目录按<a href="开始使用.txt">文字说明</a>运行校验，或查看<a href="SHA256SUMS.txt">文件摘要</a>。<a href="性能及验收报告.html">性能及验收报告</a>列出速度、精度、实测范围和限制。</p>
</section></main>
<footer class="wrap"><span>GNM Studio　/　ComfyUI_GNM　·　1.7.0</span><a href="GNM-Studio/NOTICE.md">第三方声明</a></footer></body></html>"""
    dest=folder/'开始使用.html'
    with dest.open('x',encoding='utf8') as file:file.write(html)
    return dest


def verify(page):
    folder=page.resolve().parent
    html=page.read_text('utf8')
    seconds = demo_duration(folder / "GNM-Demo.mp4")
    if (f"{seconds} 秒功能演示" not in html or
            f"{seconds // 60} 分 {seconds % 60:02d} 秒" not in html):
        raise ValueError("Demo duration changed")
    if re.search(r'<script|(?:src|href)="(?:https?:|//)',html,re.I):
        raise ValueError('Expected a local page without scripts')
    # The help displays these paths as text. A valid link to the directory
    # alone cannot tell us whether both animation importers were packaged.
    for name in ('Blender_GNM.py', 'body_blender.py'):
        target=folder/'GNM-Studio'/'desktop'/name
        if (not target.resolve().is_relative_to(folder) or not target.is_file()
                or target.stat().st_size==0 or f'<code>desktop/{name}</code>' not in html):
            raise ValueError('Missing Blender importer or instructions '+name)

    for ref in re.findall(r'(?:href|src)="([^"]+)"',html):
        name,_,anchor=unquote(ref).partition('#')
        target=(folder/name).resolve() if name else page
        if not target.is_relative_to(folder) or not target.exists():
            raise ValueError('Missing page target '+name)
        if anchor and f'id="{anchor}"' not in target.read_text('utf8'):
            raise ValueError('Missing section '+anchor)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    folder=args.folder.resolve()
    if args.check:
        verify(folder/'开始使用.html')
    else:
        print(build(folder))
