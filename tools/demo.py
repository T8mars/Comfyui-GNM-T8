"""Create an offline walkthrough with GNM mesh renders, known sample clips and app captures.

Inputs to --screens are 1920x1080 window captures and the two smaller
13-photos and 14-shots dialog captures. --body is the clothed
Body example. --node is the 15 second depth video from 05 with First-Take.
--dual, --before and --after optionally show the two solved tracks from 06.
For the full walkthrough, add --quality and --node-output. Use 16-review, 17-quality and
19-gesture captures along with the existing screenshots. Use only reviewed
images of the example, with no system paths or personal media.
"""
from __future__ import annotations
import argparse
from functools import lru_cache
import json, os, math, subprocess, sys, tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import av
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from gnmstudio import api
from desktop.workflow import ffmpeg

W,H,FPS=1920,1080,30
BG='#fff7fb'
PANEL='#ffffff'
TEXT='#0f172a'
SOFT='#475569'
ACCENT='#be185d'
BLUE='#3156c8'
AMBER='#964309'
LINE='#e8c4d4'
FONT=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'
SAMPLE=ROOT/'examples/First-Take'

@lru_cache(None)
def face(px,bold):
    return ImageFont.truetype(str(FONT/('msyhbd.ttc' if bold else 'msyh.ttc')),px)

def label(im,x,y,text,px=28,color=TEXT,bold=False,anchor='lm'):
    d=ImageDraw.Draw(im)
    f=face(px,bold)
    edge=d.textbbox((x,y),text,font=f,anchor=anchor)
    assert edge[0]>=0 and edge[2]<W and edge[1]>=0 and edge[3]<H,(text,edge)
    d.text((x,y),text,color,font=f,anchor=anchor)

def canvas():
    return Image.new('RGB',(W,H),BG)

def bar(im,x1,y,x2,pct,color=ACCENT):
    d=ImageDraw.Draw(im)
    d.rounded_rectangle((x1,y-3,x2,y+3),3,LINE)
    end=int(x1+(x2-x1)*pct)
    if end>x1+3:d.rounded_rectangle((x1,y-3,end,y+3),3,color)
    d.ellipse((end-7,y-7,end+7,y+7),color)

def paste(im,src,rect,r=12,matte=PANEL):
    x,y,w,h=rect
    if isinstance(src,np.ndarray):src=Image.fromarray(src)
    scale=min(w/src.width,h/src.height)
    a,b=round(src.width*scale),round(src.height*scale)
    if (a,b)!=src.size:src=src.resize((a,b),Image.Resampling.LANCZOS)
    card=Image.new('RGB',(w,h),matte)
    card.paste(src,((w-a)//2,(h-b)//2))
    mask=Image.new('L',(w,h))
    ImageDraw.Draw(mask).rounded_rectangle((0,0,w-1,h-1),r,255)
    im.paste(card,(x,y),mask)

def chapter(num,headline,tag):
    im=canvas()
    label(im,88,77,f'{num:02}',38,ACCENT,True)
    label(im,185,75,headline,42,TEXT,True)
    label(im,1832,80,tag,26,SOFT,False,'rm')
    ImageDraw.Draw(im).line((88,141,1832,141),LINE,2)
    return im

def shot(clip):
    with av.open(str(clip)) as c:
        for frame in c.decode(video=0):
            yield frame.to_ndarray(format='rgb24')

def still(im,seconds):
    for _ in range(round(FPS*seconds)):
        yield im

def screen(src,title,desc,num,seconds=4):
    im=canvas()
    paste(im,src,(160,35,1600,900),14,BG)
    label(im,160,1001,num,30,ACCENT,True)
    label(im,246,1000,title,34,TEXT,True)
    label(im,1760,1000,desc,28,SOFT,False,'rm')
    yield from still(im,seconds)

def opening(e,template):
    im=canvas()
    badge=Image.open(ROOT/'desktop/gnm.ico').convert('RGBA').resize((94,94),Image.Resampling.LANCZOS)
    im.paste(badge,(112,190),badge)
    label(im,236,235,'1.8.0    /    WINDOWS   x64     ·     By:T8star',28,ACCENT,True)
    label(im,105,412,'GNM Studio',106,TEXT,True)
    label(im,116,551,'从人像到三维表演',55,TEXT,True)
    label(im,118,671,'重建头型    /    编辑动作    /    导出动画',30,SOFT)
    label(im,118,876,'原生节点   /   gnm-t8     ·     t8star',28,ACCENT,True)
    for i in range(4*FPS):
        x=i/(4*FPS-1)
        yaw=-42+76*(1-math.cos(math.pi*x))*.5
        rgb,alpha=e.render(template,0,mode='clay',width=936,height=936,yaw=yaw,pitch=-6,zoom=1.16)
        view=im.copy()
        mask=Image.fromarray(np.uint8(np.clip(alpha,0,1)*255))
        view.paste(Image.fromarray(rgb),(920,95),mask)
        yield view

def compare(e,t,role1,role2):
    a,b=[api.edit(r,driver=t,smooth=1) for r in (role1,role2)]
    base=chapter(2,'同一段表演，换两个角色','15 秒   /   两个镜头   /   原速 10 fps')
    xs=(88,679,1270)
    for x,title in zip(xs,['原始视频','模板头型','参考照头型']):
        label(base,x,198,title,30,SOFT,True)
    assert len(t)==150 and t.valid.all() and t.fps==10
    shots=0
    for i,src in enumerate(shot(SAMPLE/'source.mp4')):
        im=base.copy()
        for x,rgb in zip(xs,(src,e.render(a,i,width=560,height=700)[0],e.render(b,i,width=560,height=700)[0])):
            paste(im,rgb,(x,246,560,700))
        label(im,88,1003,'镜头 0'+str(1+int(t.shots[i])),26,ACCENT,True)
        label(im,1832,1003,f'{i+1:03}  /  150 帧',25,SOFT,False,'rm')
        for j in range(3):
            view=im.copy()
            bar(view,265,1005,1555,(i*3+j)/449)
            ImageDraw.Draw(view).line((1125,995,1125,1015),TEXT,2)
            yield view
        shots+=1
    assert shots==150

def motion(e,template):
    n=7*FPS
    t=np.arange(n)/(n-1)
    def pulse(center,width):
        return np.cos(np.clip((t-center)/width,-1,1)*np.pi/2)**2
    blink=.85*(pulse(.26,.032)+pulse(.74,.035))
    values=dict(smile=.64*pulse(.5,.44),jaw=.25*pulse(.52,.24),
                blink_left=blink,blink_right=blink,brows=.2*pulse(.5,.26))
    q=e.express(api.repeat_template(template,n,FPS),values)
    c=e.curves(q)
    data=np.array(c['values'])
    base=chapter(6,'局部表情与 OpenXR 曲线','68 路具名通道   /   JSON  ·  CSV')
    names=['lip_corner_puller_l','jaw_drop','eyes_closed_l']
    colors=[ACCENT,BLUE,AMBER]
    label(base,975,250,'模板头   /   添加微笑、张口和眨眼',31,TEXT,True)
    selected=[]
    for j,(label_cn,key,col) in enumerate(zip(['左嘴角','张颌','左眼闭合'],names,colors)):
        signal=data[:,c['names'].index(key)]
        selected.append(signal)
        y=467+212*j
        label(base,975,y-130,label_cn,28,col,True)
        label(base,1140,y-130,key,23,SOFT)
        d=ImageDraw.Draw(base)
        for k in range(3):
            d.line((976,y-42*k,1816,y-42*k),LINE,1)
        d.line([(976+i*840/(n-1),y-84*a) for i,a in enumerate(signal)],col,4)
    label(base,975,970,'曲线为模型实算值，范围为 0 到 1',24,SOFT)
    for i in range(n):
        im=base.copy()
        rgb,mask=e.render(q,i,width=835,height=835,yaw=10*math.sin(t[i]*math.pi*2),zoom=1.12)
        im.paste(Image.fromarray(rgb),(65,184),Image.fromarray(np.uint8(np.clip(mask,0,1)*255)))
        x=976+round(t[i]*840)
        d=ImageDraw.Draw(im)
        d.line((x,375,x,900),TEXT,1)
        for j,(col,signal) in enumerate(zip(colors,selected)):
            y=467+212*j-float(signal[i])*84
            d.ellipse((x-6,y-6,x+6,y+6),col)
            label(im,1816,337+212*j,f'{signal[i]:.3f}',27,TEXT,False,'rm')
        yield im

def layers(e,t):
    base=chapter(7,'同一帧的八种输出','相机保持原位   /   384 × 480')
    modes=['points','overlay','clay','wire','depth','normal','mask','contour']
    for i,name in enumerate(['关键点','叠加','白模','线框','深度','法线','遮罩','轮廓']):
        x,y=106+444*(i%4),165+440*(i//4)
        label(base,x+189,y+390,name,25,SOFT,True,'mm')
    src=next(frame for i,frame in enumerate(shot(SAMPLE/'source.mp4')) if i==15)
    for i,m in enumerate(modes):
        rgb=e.render(t,15,mode=m,image=src)[0]
        x,y=106+444*(i%4),165+440*(i//4)
        paste(base,rgb,(x,y,378,352),10,'#05080e')
    yield from still(base,5)

def body_screen(src):
    base=chapter(8,'全身手动摆姿','64 个关节   /   352 维体型与骨长')
    paste(base,src,(80,190,1240,804),14,BG)
    label(base,1390,296,'挥手示例',42,ACCENT,True)
    for i,words in enumerate(['选择左肘，调整局部旋转','用镜像姿势切换挥手方向','加载七分区 UV 图集','导出带贴图的 GLB 或 OBJ']):
        y=438+104*i
        label(base,1390,y,f'0{i+1}',21,SOFT,True)
        label(base,1452,y,words,27,TEXT)
    label(base,1390,907,'姿势 JSON 可单独保存',25,SOFT)
    yield from still(base,5)

def repair_scene(e,args):
    before=api.load_take(args.before)
    after=api.load_take(args.after)
    assert len(before)==len(after)==10 and list(after.shots)==[0]*5+[1]*5
    for attr in ('identity','expression','rotations','translation','boxes','points'):
        np.testing.assert_array_equal(getattr(before,attr)[:5],getattr(after,attr)[:5])
    assert np.all(before.boxes[5:,[0,2]].mean(1)<384) and np.all(after.boxes[5:,[0,2]].mean(1)>384)
    base=chapter(3,'双人画面中的目标修正','06 RepairShot   /   0.2 倍速')
    label(base,90,221,'修正前',36,TEXT,True)
    label(base,253,222,'两个镜头都定位到左侧人物',26,SOFT)
    label(base,990,221,'修正后',36,ACCENT,True)
    label(base,1153,222,'在第二个镜头重新框选右侧人物',26,SOFT)
    for i,frame in enumerate(shot(args.dual)):
        im=base.copy()
        for x,t in ((90,before),(990,after)):
            rgb,_=e.render(t,i,mode='overlay',image=frame)
            paste(im,rgb,(x,290,840,525))
        label(im,90,900,'镜头一   /   保留原始分析' if i<5 else '镜头二   /   只重算后五帧',32,ACCENT,True)
        label(im,1830,898,f'第 {i+1:02} 帧   /   10',26,SOFT,False,'rm')
        bar(im,90,978,1830,(i+1)/10)
        yield from still(im,.5)

def node_scene(node):
    graph=json.loads((ROOT/'ComfyUI_GNM/extras/05_LongVideo.json').read_text('utf8'))
    schema={k['id']:k['type'] for k in graph['nodes']}
    assert [schema[n] for n in (1,2,4,7,8)]==['LoadVideo','Video Slice','GNMAnalyzeVideo','GNMRenderVideo','SaveVideo']
    base=chapter(10,'ComfyUI 原生视频队列','05 LongVideo   /   独立运行')
    label(base,92,232,'gnm-t8     /     工作流主链',28,ACCENT,True)
    d=ImageDraw.Draw(base)
    for i,(node_id,desc) in enumerate([(1,'读取本地视频'),(2,'设置选段'),(4,'跟踪与预测'),(7,'逐帧渲染'),(8,'保存视频')]):
        x=92
        y=306+i*131
        if i:d.line((x+40,y-38,x+40,y),ACCENT,3)
        d.rounded_rectangle((x,y,x+601,y+93),14,PANEL,outline=LINE,width=2)
        label(base,x+24,y+46,'0'+str(i+1),25,ACCENT,True)
        label(base,x+84,y+46,schema[node_id],24,TEXT,True)
        label(base,x+576,y+46,desc,24,SOFT,False,'rm')
    label(base,764,232,'原片',28,SOFT,True)
    label(base,1312,232,'宿主队列导出的深度视频',28,SOFT,True)
    counter=0
    for a,b in zip(shot(SAMPLE/'source.mp4'),shot(node),strict=True):
        if counter>=80: break
        im=base.copy()
        paste(im,a,(764,302,512,640))
        paste(im,b,(1312,302,512,640))
        label(im,764,991,'示例取前 8 秒，原速播放',24,SOFT)
        label(im,1824,991,f'{counter/10:.1f} s',24,ACCENT,True,'rm')
        counter+=1
        yield from still(im,.1)
    assert counter==80

def gesture_scene(e):
    from desktop import body_capture, body_stage
    from gnmstudio import body
    model=e._get("body")
    pose=body.Pose.neutral(model)
    src=body_stage.MOVIE
    take=body_capture.analyze(src,model,pose)
    assert len(take.valid)==96 and take.valid.all()
    stage=body_stage.Stage(model,pose,None,take,(src,body_stage.stamp(src)))
    base=chapter(8,"从全身视频提取动作","96 帧   /   单人   /   24 fps")
    label(base,260,200,"原片与跟踪点",28,SOFT,True)
    label(base,1054,200,"三维动作回放",28,ACCENT,True)
    label(base,220,1012,"视频动作   /   试用示例",25,SOFT)
    label(base,1700,1012,"默认关节平滑   ·   稳脚",25,SOFT,False,"rm")
    try:
        for i in range(96):
            image,_,caption=stage.render(i,1480,740,0,0,1,"material",True,True,False)
            assert caption=="原片"
            im=base.copy()
            paste(im,image,(220,235,1480,740),12,BG)
            bar(im,620,1012,1300,(i+1)/96)
            yield from still(im,(round((i+1)*FPS/24)-round(i*FPS/24))/FPS)
    finally:
        stage.close()


def evidence_scene(engine, zoom):
    """Render both new exercises. The right panel uses actual solver output."""
    from desktop import body_capture, body_stage
    from gnmstudio import body
    model = engine._get("body")
    pose = body.Pose.neutral(model)
    file = body_stage.MOVIE.with_name("Body-Zoom.mp4" if zoom else "Body-Occlusion.mp4")
    take = body_capture.analyze(file, model, pose)
    assert take.valid.all() and len(take) == (72 if zoom else 96)
    if zoom:
        assert take.camera_motion is not None and take.translation[-1, 2] < -.25
    else:
        assert np.all(take.joint_source[12:22, 25:29] != 0)
        assert np.all(take.joint_source[48:58, [13, 15]] != 0)
    base = chapter(8, "变焦时识别后退" if zoom else "手脚被遮住时继续跟踪", "视频动作   /   深度与遮挡")
    stage = body_stage.Stage(model, pose, None, take, (file, body_stage.stamp(file)))
    label(base, 88, 200, "合成原片", 26, SOFT, True)
    label(base, 605, 200, "侧视   /   相机补偿后" if zoom else "自动恢复的动作", 26, ACCENT, True)
    label(base, 1282, 200, "骨盆前后位移" if zoom else "关节来源", 26, SOFT, True)
    draw = ImageDraw.Draw(base)
    draw.rounded_rectangle((1260, 251, 1830, 902), 20, PANEL)
    if zoom:
        z = take.translation[:, 2] * 100.
        coords = [(1306 + round(i * 465/(len(take)-1)), round(536 - 246*v/max(1., max(abs(z)))))
                  for i, v in enumerate(z)]
        for y in (536, 659, 782):
            draw.line((1306, y, 1772, y), LINE, 2)
        draw.line(coords, SOFT, 3)
        label(base, 1306, 480, "开始", 23, SOFT)
        label(base, 1772, 480, "结束", 23, SOFT, False, "ra")
        label(base, 1306, 829, "相对估计    /    cm", 24, SOFT)
    else:
        label(base, 1306, 330, "左侧", 24, SOFT)
        label(base, 1568, 330, "右侧", 24, SOFT)
        label(base, 1306, 823, "补间来自相邻帧的动作", 25, BLUE)
    label(base, 88, 979, "原片中的人物大小近似不变，背景逐渐放大。" if zoom else
          "先挡住双腿，再挡住抬起的手臂。", 28, TEXT, True)
    label(base, 1828, 982, "慢速回放   /   相对位置估计" if zoom else "遮挡处短暂停留，便于观察",
          24, SOFT, False, "rm")
    # 5 seconds for each exercise. Use a longer view of the two occlusions.
    counts = [round((i+1)*FPS/24)-round(i*FPS/24) for i in range(len(take))]
    if zoom:
        counts = [round((i+1)*150/72)-round(i*150/72) for i in range(len(take))]
    else:
        counts[17] += 15
        counts[53] += 15
    try:
        for i, count in enumerate(counts):
            pixels, _, caption = stage.render(i, 1148, 650, 90 if zoom else 0, 0, 1., "material", True, True, False)
            assert caption == "原片"
            im = base.copy()
            paste(im, pixels, (88, 251, 1148, 650), 14, BG)
            draw = ImageDraw.Draw(im)
            if zoom:
                label(im, 1306, 307, f"背景缩放    {take.camera_motion[i,0]:.3f} ×", 27, SOFT)
                label(im, 1306, 366, f"{z[i]:+.1f} cm", 54, ACCENT, True)
                if i:
                    draw.line(coords[:i+1], ACCENT, 5)
                x, y = coords[i]
                draw.ellipse((x-10, y-10, x+10, y+10), ACCENT)
            else:
                for k, joint in enumerate((13, 15, 25, 27)):
                    for side in (0, 1):
                        state = int(take.joint_source[i,joint+side])
                        x, y = 1306+262*side, 418+92*k
                        label(im,x,y,("肘","腕","膝","踝")[k],30,TEXT,True)
                        label(im,x+76,y,("观测","补间","保持","缺失")[state],30,
                              (ACCENT,BLUE,AMBER,'#b91c1c')[state],True)
            bar(im, 88, 935, 1830, (i+1)/len(take))
            yield from still(im, count / FPS)
    finally:
        stage.close()


def finish_scene(args):
    base=chapter(9,"Mitsuba  精渲","路径追踪   /   三点布光   /   线性 EXR")
    dialog=Image.open(args.screens/"17-quality.png").convert("RGB")
    paste(base,dialog,(96,213,526,610),14,BG)
    label(base,110,890,"先渲染当前帧",31,ACCENT,True)
    label(base,110,947,"再选序列或带原声的视频",26,SOFT)
    for x,name,title in [(677,"hd","青瓷   /   64 采样"),(1281,"fine","陶土   /   256 采样")]:
        path,=args.quality.glob(name+"_*"+"/preview.png")
        source=Image.open(path).convert("RGB")
        paste(base,source,(x,205,548,716),12,BG)
        label(base,x+274,968,title,27,SOFT,False,"mm")
    yield from still(base,6)


def resume_assets(folder):
    """Bind standard 07/08 assets by job. A second VFR run uses the same prefixes."""
    folder=folder.resolve(strict=True)
    patterns=("animation_source_*/take.npz", "resumed_*/take.npz", "animation_*/performance.glb",
              "live2d_*/performance.motion3.json", "videos/resume_*.mp4")
    if tuple(folder.parts[-3:])==("host","output","GNM"):
        run=folder.parents[2]
        jobs=[run/"07_animation.json",run/"08_resume.json"]
    else:
        jobs=[]
    if any(p.is_file() for p in jobs):
        if not all(p.is_file() for p in jobs):
            raise ValueError("Missing 07 or 08 queue history")
        def history(path):
            job=json.loads(path.read_text("utf8"))
            if job["status"]["status_str"]!="success":
                raise ValueError(f"Unsuccessful job: {path.stem}")
            return job["outputs"]
        anim,resume=map(history,jobs)
        movie,=resume["7"]["images"]
        if movie["type"]!="output":
            raise ValueError("Expected saved 08 output")
        names=[anim["9"]["text"][0]+"/take.npz",resume["11"]["text"][0]+"/take.npz",
               anim["10"]["text"][0]+"/performance.glb",anim["11"]["text"][0]+"/performance.motion3.json",
               movie["subfolder"]+"/"+movie["filename"]]
        paths=[]
        for name,pattern in zip(names,patterns,strict=True):
            parts=name.replace("\\","/").split("/")
            if len(parts)!=3 or parts[0]!="GNM" or any(p in ("",".","..") or ":" in p for p in parts):
                raise ValueError("Invalid relative GNM output")
            item=Path(*parts[1:])
            if not item.match(pattern):
                raise ValueError("Unexpected job output: "+pattern)
            paths.append(folder/item)
    else:
        paths=[]
        for pattern in patterns:
            matches=list(folder.glob(pattern))
            if len(matches)!=1:
                raise ValueError("Use the original queue directory or a single reviewed run for "+pattern)
            paths.append(matches[0])
    if not all(p.resolve().is_relative_to(folder) and p.is_file() for p in paths):
        raise ValueError("Missing or external animation asset")
    return tuple(paths)


def resume_scene(folder):
    base=chapter(10,"继续编辑已保存的表演","07  Animation   →   08  ResumeTake")
    source,resumed,_,motion,src=resume_assets(folder)
    take=api.load_take(resumed)
    assert len(api.load_take(source))==30 and len(take)==20 and take.valid.all()
    assert len(json.loads(motion.read_text("utf8"))["Curves"])==11
    label(base,116,278,"07   导出动作资产",38,ACCENT,True)
    label(base,116,365,"同一段视频，保存三种文件",28,SOFT)
    for i,(fmt,desc) in enumerate((("NPZ","三维表演参数"),("GLB","30 帧顶点动画"),("Live2D","11 路参数曲线"))):
        y=456+82*i
        label(base,118,y,fmt,30,TEXT,True)
        label(base,335,y,desc,28,SOFT)
    label(base,116,787,"08   取出其中 20 帧",38,ACCENT,True)
    label(base,116,874,"重新关联原片，调整微笑，另存为叠加视频",28,SOFT)
    label(base,1738,983,"宿主输出   /   0.5 倍速",25,SOFT,False,"rm")
    frames=0
    for rgb in shot(src):
        im=base.copy()
        paste(im,rgb,(966,196,771,742),14,BG)
        frames+=1
        bar(im,971,983,1341,frames/20)
        yield from still(im,.2)
    assert frames==20
    yield from still(im,1)


def projects_scene(screens):
    im = chapter(12, '为每次调整保留快照', 'Ctrl + Shift + S   /   Ctrl + P')
    with Image.open(screens/'30-named.png') as src:
        paste(im, src.convert("RGB"), (94, 275, 704, 338), 14, BG)
    label(im, 114, 710, '命名保存    Ctrl + Shift + S', 34, ACCENT, True)
    label(im, 114, 782, '给当前机位命名，保留已有版本。', 31, TEXT)
    label(im, 114, 846, '按 Ctrl + P 搜索快照，双击重开。', 31, TEXT)
    with Image.open(screens/'29-projects.png') as src:
        paste(im, src.convert("RGB"), (882, 195, 953, 780), 14, BG)
    yield from still(im, 6)


def updates_scene(screens, number=12):
    im=chapter(number,'更新程序与查看资源','F1   /   软件更新')
    for x,filename in ((83,'26-update.png'),(987,'27-t8star.png')):
        with Image.open(screens/filename) as src:
            paste(im,src.convert("RGB"),(x,185,850,704),14,BG)
    label(im,508,975,'开启自动下载后，下次启动安装',32,TEXT,True,'mm')
    label(im,1412,975,'点击 By:T8star 查看或复制链接',32,ACCENT,True,'mm')
    yield from still(im,6)


def closing():
    im=canvas()
    label(im,960,275,'GNM Studio   /   ComfyUI_GNM',68,TEXT,True,'mm')
    label(im,960,457,'桌面版点「打开示例」     ·     节点版从 01 Portrait 开始',38,ACCENT,True,'mm')
    label(im,960,625,'操作步骤与设备选择见《中文使用说明》',30,SOFT,False,'mm')
    label(im,960,745,'By:T8star     /     F1 → 软件更新',28,ACCENT,True,'mm')
    label(im,960,889,'合成人像素材    Google LLC · GNM Team    /    Apache License 2.0',24,SOFT,False,'mm')
    yield from still(im,4)

def scenes(args,e):
    def window(file):return Image.open(args.screens/(file+'.png')).convert('RGB')
    t=api.load_take(SAMPLE/'take.npz')
    a=api.load_take(SAMPLE/'card.npz')
    b=api.load_take(SAMPLE/'role.npz')
    yield '开场',opening(e,a)
    yield '桌面对照',screen(window('03-compare'),'打开示例，按 C 对比','拖动分隔线，检查原图与精修后的几何','01',5)
    yield '整理照片',screen(window('13-photos'),'筛选角色参考照','核对角度和误差，保留清晰的照片再计算','01',4)
    yield '表演迁移',compare(e,t,a,b)
    yield '分镜检查',screen(window('14-shots'),'核对切镜位置','按 Ctrl + B 对照相邻画面，保存切点后重新分析','03',4)
    yield '修正镜头',screen(window('10-repair'),'只重算当前镜头','在原图框选目标，按 Ctrl + R 向前后两端跟踪','03',5)
    if args.dual:
        yield '双人换位',repair_scene(e,args)
    yield '视频精修',screen(window('09-refine'),'选择视频精修加速','使用相同步数，对照原始解复查口型和眨眼','04',5)
    if args.quality:
        yield '逐帧质检',screen(window('16-review'),'双击表格定位误差峰值','只精修本镜可保留其他镜头的结果','04',5)
    yield '表情编辑',screen(window('07-expressions'),'给模板头添加表情','记录首尾帧，开启局部表情插值','05',4)
    yield '表情曲线',motion(e,a)
    yield '输出图层',layers(e,t)
    yield '全身手动摆姿',body_screen(Image.open(args.body).convert('RGB'))
    if args.quality:
        yield '视频动作',screen(window('19-gesture'),'从单人视频提取动作','身体摆姿 → 视频动作 → 试用示例','08',4)
        yield '动作回放',gesture_scene(e)
        if args.details:
            yield '变焦与后退',evidence_scene(e, True)
            yield '局部遮挡',evidence_scene(e, False)
    yield '导出',screen(window('06-output'),'选择图层和输出范围','Ctrl + E 打开导出面板，每次写入新目录','09',4)
    if args.quality:
        yield '精渲',finish_scene(args)
    yield '节点工作流',node_scene(args.node)
    if args.node_output:
        yield '继续编辑',resume_scene(args.node_output)
    if args.details:
        yield '核验精度',screen(window('23-check'),'检查 Tensor Core 结果','在模型与设置中选核验档，再点本机测速','11',5)
    if args.projects:
        yield '时间跳转',screen(window('28-time'),'直接定位到切镜处','按 Ctrl + G 输入 00:10.000，跳到示例第 101 帧','12',4)
        yield '工程快照',projects_scene(args.screens)
    if args.updates:
        yield '更新与资源',updates_scene(args.screens, 13 if args.projects else 12)
    yield '片尾',closing()

def run(args):
    if args.node_output:
        resume_assets(args.node_output)
    out=args.output.resolve()
    if out.exists():raise FileExistsError(out)
    out.parent.mkdir(exist_ok=True,parents=True)
    e=api.Engine(ROOT/'models')
    count=0
    try:
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            path=Path(tmp)/'video.mp4'
            ff=[str(ffmpeg()),'-nostdin','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24',
                '-s',f'{W}x{H}','-r',str(FPS),'-i','pipe:0','-map_metadata','-1','-an',
                '-c:v','libx264','-threads','5','-pix_fmt','yuv420p','-crf','15','-preset','fast',
                '-vf','scale=in_range=full:out_range=tv:out_color_matrix=bt709',
                '-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',
                '-movflags','+faststart',str(path)]
            with subprocess.Popen(ff,stdin=subprocess.PIPE) as p:
                for name,frames in scenes(args,e):
                    print(name,count/FPS,flush=True)
                    for im in frames:
                        assert im.size==(W,H) and im.mode=='RGB'
                        p.stdin.write(im.tobytes())
                        count+=1
                p.stdin.close()
                if p.wait()!=0:raise RuntimeError('FFmpeg error')
            with av.open(str(path)) as c:
                v=c.streams.video[0]
                assert not c.streams.audio and v.average_rate==FPS
                n=0
                for frame in c.decode(video=0):
                    assert (frame.width,frame.height)==(W,H)
                    assert abs(float(frame.pts*frame.time_base)-n/FPS)<.0001
                    n+=1
                expected=(84 if args.dual else 79)+(19 if args.quality else 0)+(5 if args.node_output else 0)+(15 if args.details else 0)+(6 if args.updates else 0)+(10 if args.projects else 0)
                assert n==count==expected*FPS,(n,count,expected)
            path.rename(out)
            print(out,count,out.stat().st_size)
    finally:
        e.close()

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for item in ['screens','node','body','output']:
        parser.add_argument('--'+item,required=True,type=Path)
    for item in ['dual','before','after']:
        parser.add_argument('--'+item,type=Path)
    parser.add_argument('--quality',type=Path,help='benchmark_quality.py output, enables desktop rendering scenes')
    parser.add_argument('--node-output',type=Path,help='isolated GNM output of unmodified 07 and 08')
    parser.add_argument('--details',action='store_true',help='Add the camera, occlusion and precision checks')
    parser.add_argument('--projects',action='store_true',help='Add the 28-time, 29-projects and 30-named captures')
    parser.add_argument('--updates',action='store_true',help='Add 26-update and 27-t8star dialogs')
    options=parser.parse_args()
    if options.details and not options.quality:
        parser.error('Use --quality together with --details')
    if len([p for p in (options.dual,options.before,options.after) if p]) not in (0,3):
        parser.error('Pass --dual, --before and --after together')
    run(options)
