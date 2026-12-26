"""Local diagnostics. No automatic installation, model downloads or uploads."""
from pathlib import Path
import sys, subprocess, os, traceback, tempfile
ROOT=Path(__file__).resolve().parent
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
def check():
    import tkinter as tk
    import numpy as np
    from desktop.app import production_api, Studio
    from desktop.workflow import ffmpeg, paths_from_settings, open_project, Encoder
    from gnmstudio import assets, __version__
    api=production_api()
    path=paths_from_settings()['model']
    full='--full' in sys.argv[1:]
    photos=[p for p in sys.argv[1:] if not p.startswith('--')]
    print('GNM Studio',__version__,'· Python',sys.version)
    print('解释器',sys.executable)
    print('模型目录',path)
    try:
        print('FFmpeg',subprocess.check_output([ffmpeg(),'-version'],creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)).splitlines()[0].decode('utf8',errors='replace'))
    except (OSError, RuntimeError, subprocess.CalledProcessError):
        if full: raise
        print('未配置 FFmpeg，部分视频功能暂不可用')
    app=tk.Tk()
    app.withdraw()
    studio=Studio(app)
    app.update_idletasks()
    print('Tk',app.tk.call('info','patchlevel'),'UI OK')
    engine=api.Engine(path,device='cuda' if '--cuda' in sys.argv[1:] else 'cpu')
    try:
        print(engine.report(verify=True))
        if full:
            for key in assets.REL:
                assets.resolve(path,key)
            print('7 组完整模型 · 11 个文件 SHA-256 通过')
            for name in ('desktop/gnm.ico','gnmstudio/cuda/gnm_cuda.dll'):
                if not (ROOT/name).is_file(): raise FileNotFoundError(name)
            from desktop import quality
            for key in ('yunet','person','pose'):
                assets.resolve(path,key,verify=True)
            print('多人选脸辅助模型 SHA-256 通过')
            print('2 个身体动作模型 SHA-256 通过')
            if (ROOT/'runtime/python312._pth').exists() or (quality.runtime()/'manifest.json').exists():
                print('精渲组件校验通过',quality.verify(quality.runtime()),'个文件')
            else:
                print('可选精渲组件未配置')
            groups=ROOT/'gnmstudio/_google/prediction/data/fitter/vertex_groups'
            if len(list(groups.glob('*.npz')))!=8:
                raise ValueError('精修顶点组缺失')
            example=ROOT/'data/projects/First-Take'
            if not (example/'scene.json').is_file():
                example=ROOT/'examples/First-Take'
            media,take,card,_,_,missing=open_project(example/'scene.json',api)
            try:
                assert not missing and len(media)==len(take)==150 and take.valid.all() and card.valid.any()
                print('示例重开及素材解码通过',media.size,media.fps)
                with tempfile.TemporaryDirectory(dir=ROOT/'data') as tmp:
                    from desktop.alembic_export import self_test
                    if self_test(Path(tmp))!=6:
                        raise ValueError('Alembic 回读失败')
                    print('Alembic 变帧率与切镜回读通过')
                    video=Path(tmp)/'quick-check.mp4'
                    writer=Encoder(video,384,480,take.fps)
                    try:
                        for i in (0,1,2):
                            rgb,_=engine.render(take,i,'overlay',media[i])
                            writer.add(rgb)
                    except BaseException:
                        writer.finish(cancel=True)
                        raise
                    writer.finish()
                    import av
                    with av.open(str(video)) as decoded:
                        assert sum(1 for _ in decoded.decode(video=0))==3
                    print('视频渲染、编码与回读通过')
            finally:
                if media: media.close()
        t=engine.template()
        im,m=engine.render(t,width=384,height=384)
        assert im.shape==(384,384,3) and 0<m.mean()<1
        print('模板渲染通过')
        if photos or full:
            from PIL import Image
            with Image.open(photos[0] if photos else example/'portrait.jpg') as im:
                sample=np.asarray(im.convert('RGB'))
            tr=engine.track([sample])
            assert tr.valid.all(),'样图无法定位人脸'
            t=engine.predict([sample],tr)
            print('图像预测通过',t.meta.get('tracking'),t.meta.get('prediction'))
        v,f=engine.mesh(t)
        c=engine.curves(t)
        assert len(c['names'])==68 and np.isfinite(v).all()
        print('网格',len(v),len(f),'OpenXR',len(c['names']))
        if '--fit' in sys.argv[1:]:
            fit=engine.refine(t,steps=250)
            print('精修已完成',fit.meta.get('refinement'))
    finally:
        engine.close()
        studio.worker.close()
        app.destroy()
    print('PASS')

if __name__=='__main__':
    from contextlib import redirect_stdout
    (ROOT/'data').mkdir(exist_ok=True)
    log=ROOT/'data'/'diagnostics.txt'
    with log.open('w',encoding='utf8',buffering=1) as stream,redirect_stdout(stream):
        try:check()
        except Exception:
            traceback.print_exc(file=stream)
            raise
