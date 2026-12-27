"""Create the offline release guide. Optional build dependency: markdown-it-py.

Supply reviewed window captures of the synthetic First-Take and Body examples.
"""
from pathlib import Path
from html import escape
from base64 import b64encode
import re, argparse
from markdown_it import MarkdownIt

ROOT=Path(__file__).resolve().parents[1]

CSS="""
:root{color-scheme:light;--bg:#fffafd;--panel:#f8fafc;--line:#dbe2ec;--text:#0f172a;--muted:#475569;--a:#be185d}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:17px/1.85 'Microsoft YaHei UI','Microsoft YaHei',system-ui,sans-serif;overflow-wrap:anywhere}
a{color:var(--a);text-decoration:none}a:hover,a:focus-visible{text-decoration:underline}a:focus-visible{outline:3px solid #3156c8;outline-offset:3px}
::selection{color:#fff;background:var(--a)}
nav,main{max-width:1430px;padding:0 4vw;margin:auto}
nav{padding-block:22px;display:flex;align-items:center;justify-content:space-between;font-size:.92em}
nav strong{font-size:21px;letter-spacing:1px;font-weight:800;color:#0f172a}
nav b{color:var(--a);margin-left:8px;font-size:17px}
nav div{display:flex;gap:26px}
header{border-bottom:1px solid #f7d2e1;background:#ffedf3}
main{display:grid;grid-template-columns:225px minmax(0,1fr);gap:4.6vw;margin-block:40px 92px}
aside{position:sticky;top:24px;align-self:start;border-right:1px solid var(--line);padding-right:22px;max-height:92vh;overflow:auto}
aside p{font-size:13px;color:var(--a);margin:0 0 14px;letter-spacing:2px}
aside a{display:block;color:var(--text);font-size:16px;line-height:1.6;padding:6px 0}
aside a.sub{padding-left:16px;font-size:14px;color:var(--muted)}
aside a:hover{color:var(--a)}
article{max-width:1050px}
.hero{display:grid;grid-template-columns:0.83fr 1fr;gap:26px;align-items:center;background:linear-gradient(114deg,#ffedf3,#f5f7ff 65%);border:1px solid #f7d2e1;border-radius:19px;padding:32px}
.hero small{color:var(--a);font-size:14px;letter-spacing:1.5px}
.hero p{color:var(--muted);font-size:15px;margin-block:12px 22px}
.hero a{display:inline-block;font-weight:bold;background:var(--a);color:#fff;border-radius:7px;padding:9px 19px;font-size:16px}
.hero img{width:100%;height:auto;border-radius:9px;border:1px solid var(--line)}
h1{font-size:clamp(26px,3.1vw,45px);margin:8px 0;line-height:1.3;letter-spacing:.02em}
h2{font-size:30px;margin:60px 0 22px;padding-top:24px;border-top:1px solid var(--line);line-height:1.45}
h3{font-size:22px;line-height:1.5;color:var(--a);margin:40px 0 15px}
h2,h3{scroll-margin-top:20px}
h2:target,h3:target{color:#9d174d}
ol,ul{padding-left:1.7em}li{padding-left:4px;margin:10px 0}li::marker{color:var(--a);font-weight:700}
strong{color:#0f172a}
code{font: .91em/1.6 Consolas,'Microsoft YaHei',monospace;color:#9d174d;background:#fce7f3;padding:.15em .35em;border-radius:5px;white-space:pre-wrap;overflow-wrap:anywhere}
pre{padding:18px;background:#f8fafc;border:1px solid var(--line);border-radius:12px;white-space:pre-wrap}pre code{background:none;padding:0}
table{width:100%;border-collapse:separate;border-spacing:0;margin:20px 0;border-radius:10px;border:1px solid var(--line);overflow:hidden;font-size:.94em}
th,td{text-align:left;vertical-align:top;padding:13px 16px}
th{color:var(--a);background:#fdf2f8}
td{border-top:1px solid var(--line)}
td:first-child,th:first-child{width:27%;font-weight:bold}
tr:nth-child(2n){background:var(--panel)}
figure{margin:28px 0 32px;padding:10px;border:1px solid var(--line);border-radius:14px;background:#ffffff}
figure img{max-width:100%;display:block;margin:auto;border-radius:8px;border:1px solid var(--line)}
.pair{display:grid;grid-template-columns:2fr 3fr;gap:14px;align-items:start;margin:24px 0}
.pair figure{margin:0}
@media(max-width:660px){.pair{grid-template-columns:1fr}}
figcaption{padding:11px 5px 1px;font-size:14px;color:var(--muted);text-align:center}
footer{padding:24px 0;color:var(--muted);font-size:14px;display:flex;gap:1em;flex-wrap:wrap}
@media(max-width:930px){main{display:block;margin-top:18px}aside{position:static;border:0;display:flex;flex-wrap:wrap;gap:5px 17px;padding-bottom:15px}aside .sub,aside p{display:none}nav div{gap:12px}body{font-size:16px}}
@media(max-width:660px){.hero{display:flex;flex-direction:column;padding:22px;gap:18px}nav{align-items:start;flex-direction:column;padding:15px 4vw}nav div{flex-wrap:wrap}h2{margin-top:34px;font-size:24px}th,td{padding:9px}td:first-child,th:first-child{width:32%}}
@media print{body{background:white;color:#181e23;font-size:11pt}aside,header,.hero a,footer{display:none}main{display:block;margin:0;padding:0}h2,h3,strong,code,th,figcaption,.hero *{color:#123742!important}figure,pre,code,.hero,tr,th{background:white!important}h2,h3{break-after:avoid}figure,tr{break-inside:avoid}img{max-height:15cm;object-fit:contain}}
"""

def img(path):
    data=path.read_bytes()
    if not data.startswith(b'\x89PNG\r\n\x1a\n'):raise ValueError('PNG required')
    return 'data:image/png;base64,'+b64encode(data).decode('ascii')

def create(screens,body,guide,out):
    md=MarkdownIt('commonmark',{'html':False}).enable('table')
    title,rest=guide.read_text('utf8').strip().split('\n',1)
    version=re.search(r'\b\d+\.\d+\.\d+\b',title).group()
    parts=re.split('^(##+ .*)$',rest,flags=re.M)
    links=[]
    blocks=[]
    anchors={}
    figures={
        '逐帧质检和单镜头精修':(screens/'16-review.png','示例第 39 帧的当前误差为 1.12 px。勾选叠加初始解，可按同一刻度比较精修前后的差异。'),
        '从视频制作全身动作':(screens/'19-gesture.png','左侧是原片和观测点，右侧是三维重建结果。可旋转检查肢体遮挡处和脚底接触。'),
        '核对 Tensor Core 精度':(screens/'23-check.png','逐帧核验会使用两次计算，保留 CUDA FP32 结果。看实际设备和保留帧数再判断。'),
        '检查前后位移和遮挡':(screens/'22-depth.png','内置局部遮挡示例中，左肘和左腕由相邻动作补间，其余清楚的关节可以继续跟踪。'),
        '在自己的电脑上测速':(screens/'15-benchmark.png','本次样例使用 8 帧。不同硬件、负载及片长的速度可能不同。选择设备后请保存设置。'),
        '检查镜头边界':(screens/'14-shots.png','按 Ctrl+B 对照上一帧与当前帧。示例的第二个镜头从第 101 帧开始。'),
        '整理参考照片':(screens/'13-photos.png','查看照片顺序、有效状态与关键点误差。保留需要的照片，另存快照后重新计算。'),
        '先看一段做好的表演':(screens/'03-compare.png','按 C 拖动白模与原图之间的分隔线。画面下方是两段镜头和 150 帧时间线。'),
        '从视频提取动作':(screens/'07-expressions.png','模板头的局部表情可以记录首尾两组权重，拖动时间线复查过渡。'),
        '修正一个镜头':(screens/'10-repair.png','选择目标最清晰的一帧，在原图拖出人脸框，按 Ctrl+R。先核对完整的镜头范围。'),
        '选择定位和精修方式':(screens/'09-refine.png','视频精修加速默认关闭。保留原始解，比较嘴唇、闭眼和转头的时机。'),
        '交给其他软件':(body,'身体摆姿窗口中的挥手示例。右侧可调整关节、切换贴图并导出 GLB。'),
        '选设备与控制内存':(screens/'05-openxr.png','在表演面板打开曲线窗口，点选张颌、闭眼或嘴角通道，点击曲线可直接定位。'),
    }
    def figure(file,caption):
        return (f'<figure><img data-scene="{escape(file.stem)}" loading="lazy" src="{img(file)}" alt="{escape(caption)}">'
                f'<figcaption>{escape(caption)}</figcaption></figure>')
    for index in range(1,len(parts),2):
        marks,word=parts[index].split(' ',1)
        anchor=f's{index}'
        anchors[word]=anchor
        level=len(marks)
        kind='sub' if level==3 else 'main'
        links.append(f'<a class="{kind}" href="#{anchor}">{escape(word)}</a>')
        blocks.append(f'<h{level} id="{anchor}">{escape(word)}</h{level}>')
        blocks.append(md.render(parts[index+1]))
        if word in figures:
            blocks.append(figure(*figures[word]))
        if word=='找回工程和素材' and (screens/'29-projects.png').is_file():
            blocks.extend(['<div class="pair">',
                figure(screens/'30-named.png','按 Ctrl+Shift+S 输入名称。预览文字显示磁盘目录名。'),
                figure(screens/'29-projects.png','在快照中搜索“对白”。列表中的每一行都是一个独立版本。'),
                '</div>'])
        if word=='精确跳到某一帧' and (screens/'28-time.png').is_file():
            blocks.append(figure(screens/'28-time.png','示例的 00:10.000 对应第 101 帧。时间线的蓝线表示切镜。'))
        if word=='软件更新与回退' and (screens/'26-update.png').is_file():
            blocks.extend(['<div class="pair">',
                figure(screens/'26-update.png','更新默认手动检查。选择自动下载后，保存并退出，下次启动安装。'),
                figure(screens/'27-t8star.png','打开 By:T8star 可查看七个资源入口。点击复制链接不会启动浏览器。'),
                '</div>'])
        if word=='检查前后位移和遮挡':
            blocks.append(figure(screens/'21-depth.png','变焦与后退示例中，程序根据背景缩放补偿镜头运动。曲线向下表示人物正在远离镜头。'))
            blocks.append(figure(screens/'25-stance.png','纯色背景中，橙字表示正在按原地稳脚假设估算变焦。若人物确实在滑行，请关闭稳脚重算。'))
        if word=='用 Mitsuba 渲染头部':
            blocks.extend(['<div class="pair">',
                figure(screens/'17-quality.png','单帧、透明序列和 MP4 共用输出尺寸。点「开始精渲」前先确认当前帧。'),
                figure(screens/'20-beauty.png','示例第 16 帧的陶土材质，转动机位后用 CUDA 每像素采样 256 次。'),
                '</div>'])
        if word=='选择定位和精修方式':
            blocks.extend(['<div class="pair">',
                figure(screens/'11-confirm.png','修正前核对镜头范围、预测设备和精修步数。'),
                figure(screens/'12-review.png','在模型与设置中切换定位档。离线包已含两套 GLR。'),
                '</div>'])
    missing = set(figures) - set(anchors)
    if missing or '用 Mitsuba 渲染头部' not in anchors:
        raise ValueError('Missing guide sections '+repr(sorted(missing)))
    html=f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="referrer" content="no-referrer"><meta http-equiv="x-dns-prefetch-control" content="off">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src data:">
<title>{escape(title[2:])}</title><style>{CSS}</style></head>
<body id="top"><header><nav><strong>GNM <b>STUDIO {escape(version)}　·　By:T8star</b></strong>
<div><a href="#{anchors['ComfyUI 节点']}">ComfyUI 节点</a><a href="#{anchors['常见问题']}">常见问题</a><a href="./GNM-Demo.mp4">观看演示</a></div>
</nav></header><main>
<aside aria-label="目录"><p>操作指南</p>{''.join(links)}</aside>
<article>
<div class="hero"><div><small>WINDOWS　/　离线使用手册</small>
<h1>从人像到<br>三维表演</h1><p>先用 15 秒的内置示例换一次头型，再导入自己的照片和视频。</p>
<a href="#{anchors['先看一段做好的表演']}">打开示例教程　↓</a></div>
<img src="{img(screens/'04-normal.png')}" alt="GNM Studio 法线图与镜头面板"></div>
{md.render(parts[0])}{''.join(blocks)}
<footer><a href="#top">返回顶部 ↑</a><span>示例人像来自 Google GNM 合成素材。来源说明见随包 NOTICE.md。</span></footer>
</article></main></body></html>"""
    if out.exists():raise FileExistsError(out)
    out.write_text(html,'utf8')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--screens',type=Path,required=True)
    p.add_argument('--body',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    opts=p.parse_args()
    create(opts.screens,opts.body,ROOT/'中文使用说明.md',opts.output)
