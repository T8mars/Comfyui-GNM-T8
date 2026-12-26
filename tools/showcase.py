"""Reproduce the legacy v1.0 example in a new folder from historical test assets."""
import argparse,json,subprocess,shutil,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from gnmstudio import api
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output',required=True,type=Path)
dest=parser.parse_args().output.resolve()
source=next((ROOT/"work/up").glob("*/gnm/prediction/fitter/sample_data"))
dest.mkdir(exist_ok=False,parents=True)
out=dest/'GNM-Studio/data/projects/First-Take'
out.mkdir(exist_ok=False,parents=True)
def ff(*args):
    subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-y',*map(str,args)],check=True)
ff('-i',source/'video/set_01/clip_01.mp4','-t',5,'-i',source/'video/set_02/clip_01.mp4',
   '-filter_complex','[0:v][1:v]concat=n=2:v=1:a=0[v]','-map','[v]','-an','-c:v','libx264','-crf','13',out/'source.mp4')
t=api.load_take(ROOT/'work/video_checked.npz')
api.save_take(out/'take.npz',t)
e=api.Engine(ROOT/'models')
api.save_take(out/'card.npz',e.template())
state={"offset":0,"first":0,"last":149,"frame":15,"box":None,"view":"叠加","mode":"单人视频","card_name":"模板头","use_card":False,"smooth":1}
(out/'scene.json').write_text(json.dumps(dict(format='gnm-studio',version=1,sources=['source.mp4'],state=state),ensure_ascii=False,indent=2),'utf8')
(out/'CREDITS.txt').write_text('Sources: Google LLC, GNM Team. Synthetic faces. Licensed under Apache License 2.0 (see gnmstudio/_google/LICENSE). Combined the first clip and five seconds of the second clip from gnm/prediction/fitter/sample_data/video. Added local GNM Studio tracking, camera parameters and a neutral template.\nhttps://github.com/google/GNM/tree/69a73d4e70c0daacdb2af9e71cc8e52260868781\n',encoding='utf8')
shutil.copyfile(source/'single_image/image_01.jpg',out/'portrait.jpg')
shutil.copyfile(ROOT/'work/test.npz',out/'role.npz')
def text(x,y,size,words,color='eef4f6',bold=False,enable=None):
    face='msyhbd' if bold else 'msyh'
    command=f"drawtext=fontfile='C\\:/Windows/Fonts/{face}.ttc':text='{words}':fontsize={size}:fontcolor=0x{color}:x={x}:y={y}"
    if enable: command+=f":enable='{enable}'"
    return command
header=[
    'pad=1280:720:64:138:color=0x10161e',
    'drawbox=x=64:y=37:w=4:h=36:c=0x57dcc0:t=fill',
    text(84,39,29,"GNM STUDIO",'62e7c5',True),
    text(322,40,26,"同一段表演，两个角色",bold=True),
    text(1016,46,16,"15 s    /    150 帧    /    10 fps",'acbccb'),
    text(64,101,18,"01    原始表演",'cbd9e4',True),
    text(464,101,18,"02    模板头型",'cbd9e4',True),
    text(848,101,18,"03    自定义头型",'cbd9e4',True),
    'drawbox=x=448:y=138:w=2:h=480:c=0x344152:t=fill',
    'drawbox=x=832:y=138:w=2:h=480:c=0x344152:t=fill',
    'drawbox=x=64:y=645:w=1152:h=3:c=0x354754:t=fill',
    'drawbox=x=832:y=640:w=2:h=13:c=0xa0bbc3:t=fill',
    text(64,672,16,'镜头 01     ·     0 – 10 秒','5bdec2',True,'lt(t,10)'),
    text(64,672,16,'镜头 02     ·     10 – 15 秒','5bdec2',True,'gte(t,10)'),
    text(748,672,15,'合成测试素材    /    Google GNM Team    ·    Apache 2.0','8ea4b6'),
]
graph=','.join(header)+"[bg];color=c=0x62e7c5:s=1152x4:r=10:d=15[bar];[bg][bar]overlay=x='64-1152+1152*(n/150)':y=644:shortest=1,drawbox=x=0:y=644:w=64:h=4:c=0x10161e:t=fill"
ff('-i',ROOT/'work/comparison_checked.mp4','-filter_complex',graph,'-an','-c:v','libx264','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',dest/'GNM-Demo.mp4')
