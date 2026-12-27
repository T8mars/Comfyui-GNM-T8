"""Time-aligned tracks, immutable editing operations and portable numeric projects."""
from __future__ import annotations
import copy, csv, json, math, os, tempfile, zipfile, zlib
from dataclasses import dataclass, fields, field
from pathlib import Path
from contextlib import contextmanager, nullcontext
from functools import lru_cache
from numbers import Integral, Real
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


# Only public video provenance belongs in a portable Take. In particular,
# studio_track is a cache key for a particular session and selection.
_VIDEO_SOURCE=('source_start_seconds','source_first_frame','source_last_time_seconds',
               'source_last_duration_seconds','max_cfr_error_seconds','source_sample_sha256',
               'source_content_sha256','source_display_mirrored','source_decode','source_crop_xywh')


def recorded_last_duration(item, *, strict=False):
    """Return a recorded hold for this exact last PTS, or None for a stale tail."""
    info=getattr(item,'meta',None)
    if info is None:
        info=getattr(item,'source',{})
    if 'source_last_duration_seconds' not in info:
        return None
    end=info.get('source_last_time_seconds',item.times[-1])
    if not isinstance(end,Real) or isinstance(end,(bool,np.bool_)) or end!=item.times[-1]:
        return None
    value=info['source_last_duration_seconds']
    if isinstance(value,Real) and not isinstance(value,(bool,np.bool_)):
        try:
            duration=float(value)
        except OverflowError:
            pass
        else:
            if math.isfinite(duration) and duration>0:
                return duration
    if strict:
        raise ValueError('末帧持续时间必须为正的有限秒数')
    return None


def parse_cuts(value, n):
    """Normalise explicit video shot starts. None means automatic detection.

    The first frame of a selection always starts a shot. Empty lists (or the
    text "none") explicitly disable further cuts, even at a flash. Frame
    numbers refer to source frame ordinals in the supplied selection, not PTS.
    """
    if value is None:
        return None
    if isinstance(value,str):
        text=value.strip().lower()
        if text in ('','auto'):
            return None
        if text=='none':
            return ()
        values=text.replace('，',',').split(',')
        if len(values)>=n or any(not x.strip().isascii() or not x.strip().isdigit() or len(x.strip())>12
                                 for x in values):
            raise ValueError('镜头边界请填 auto、none 或逗号分隔的新镜头首帧，如 5, 65。第一帧为 0')
        value=tuple(int(x) for x in values)
    if (not isinstance(value,(list,tuple,range,np.ndarray)) or
            isinstance(value,np.ndarray) and value.ndim!=1 or len(value)>=n):
        raise ValueError('镜头边界必须是选段内的帧号列表')
    marks=[]
    for i in value:
        if (not isinstance(i,Integral) or isinstance(i,(bool,np.bool_))
                or not (marks[-1] if marks else 0)<i<n):
            raise ValueError(f'镜头首帧必须递增且在选段内，首帧 0 无需填写，选段共 {n} 帧')
        marks.append(int(i))
    return tuple(marks)

@dataclass
class Track:
    valid: np.ndarray
    boxes: np.ndarray
    points: np.ndarray
    sigmas: np.ndarray
    shots: np.ndarray
    fps: float
    width: int
    height: int
    mode: str
    times: np.ndarray
    source: dict=field(default_factory=dict,kw_only=True)
    def __len__(self): return len(self.valid)

@dataclass
class Take(Track):
    identity: np.ndarray
    expression: np.ndarray
    rotations: np.ndarray
    translation: np.ndarray
    K: np.ndarray
    interpolated: np.ndarray
    meta: dict

    @property
    def first_frame(self):
        # Native VIDEO stores exact, possibly variable PTS relative to the
        # selected clip. A frame number is an ordinal, not rounded seconds.
        value=self.meta.get('source_first_frame')
        if value is not None:
            if type(value) is not int or not 0<=value<=2**53-len(self):
                raise ValueError('源视频起始帧号无效')
            return value
        return int(round(float(self.times[0])*self.fps))

    def slice(self,start,stop):
        obj=copy.copy(self)
        for f in fields(self):
            val=getattr(self,f.name)
            if isinstance(val,np.ndarray): setattr(obj,f.name,val[start:stop].copy())
        if not len(obj): raise ValueError("选择的帧范围为空")
        obj.meta=copy.deepcopy(self.meta)
        obj.source=copy.deepcopy(self.source)
        first,last,_=slice(start,stop).indices(len(self))
        if first or last!=len(self):
            _slice_history(obj,first,last)
            obj.source.pop('studio_track',None)
        bound=any(k in self.meta for k in ('source_first_frame','source_last_time_seconds','source_last_duration_seconds'))
        # Old VFR projects may contain only the presentation times. The full
        # track still knows the ordinal and the next PTS of a trimmed tail.
        # Leave legacy nominal-rate projects unbound, as before.
        if not bound and self.mode=='video' and (first or last!=len(self)):
            bound=(self.first_frame+first!=obj.first_frame or
                   last<len(self) and not math.isclose(float(self.times[last]-self.times[last-1]),
                                                       1/self.fps,rel_tol=1e-7,abs_tol=1e-10))
        if bound:
            obj.meta['source_first_frame']=self.first_frame+first
            if last<len(self):
                duration=float(self.times[last]-self.times[last-1])
                obj.meta['source_last_time_seconds']=float(self.times[last-1])
                obj.meta.pop('source_last_duration_seconds',None)
                if duration>0:
                    obj.meta['source_last_duration_seconds']=duration
            relative=obj.times-obj.times[0]
            obj.meta['max_cfr_error_seconds']=float(np.max(np.abs(relative-np.arange(len(obj))/obj.fps)))
            if any(key in obj.source for key in _VIDEO_SOURCE):
                for key in _VIDEO_SOURCE:
                    if key in obj.meta:
                        obj.source[key]=copy.deepcopy(obj.meta[key])
                    else:
                        obj.source.pop(key,None)
        return obj

def segment_steps(row,steps):
    """Infer counters for older preset reports with no per-segment budget."""
    length=row['last']-row['first']+1
    video=row.get('scenario')=='single_person_video'
    return int(row.get('executed_steps',steps*(2+(length-2)//64 if video else 1)))

def _slice_history(obj,first,stop):
    """Keep local indices valid when exporting a sub-range or a single card."""
    for info in (obj.meta,obj.source):
        if 'cut_frames' in info:
            info['cut_frames']=[i-first for i in info['cut_frames'] if first<i<stop]
        review=info.get('glr_review')
        if isinstance(review,dict) and 'fallback_frames' in review:
            fallback=[i-first for i in review['fallback_frames'] if first<=i<stop]
            observed=int(np.count_nonzero(np.any(obj.sigmas>0,axis=(1,2))))
            review.update(fallback_frames=fallback,fallback=len(fallback),accepted=max(0,observed-len(fallback)))
        if 'shot_repairs' in info:
            repairs=[]
            for item in info['shot_repairs']:
                if item['last']<first or item['first']>=stop: continue
                item.update(first=max(first,item['first'])-first,last=min(stop-1,item['last'])-first)
                anchor=item.get('anchor')
                if anchor is not None:
                    item['anchor']=anchor-first if first<=anchor<stop else None
                item['partial_source']=True
                repairs.append(item)
            info['shot_repairs']=repairs
    fit=obj.meta.get('refinement')
    if isinstance(fit,dict) and 'segments' in fit and 'steps' in fit:
        segments=[]
        unchanged={i-first for i in fit.get('unchanged_frames',()) if first<=i<stop}
        excluded=np.zeros(len(obj)+1,np.int32)
        if unchanged:
            excluded[np.asarray(list(unchanged))+1]=1
            np.cumsum(excluded,out=excluded)
        for row in fit['segments']:
            if row['last']<first or row['first']>=stop: continue
            row['executed_steps']=segment_steps(row,fit['steps'])
            lo,hi=max(first,row['first'])-first,min(stop-1,row['last'])-first
            rejected=int(excluded[hi+1]-excluded[lo])
            row.update(first=lo,last=hi,optimized=hi-lo+1-rejected,rejected=rejected)
            segments.append(row)
        fit.update(segments=segments,unchanged_frames=sorted(unchanged),partial_source=True,
                   executed_steps=sum(row['executed_steps'] for row in segments))
        if 'fast_video' in fit:
            fit['fast_video']=any(row.get('solver')=='compact_video' for row in segments)

def blank(n,width,height,fps=30.,mode='batch'):
    if (not 0<n<=200000 or not math.isfinite(fps) or not 0<fps<=10000
            or min(width,height)<=0 or max(width,height)>65535):
        raise ValueError('帧数、尺寸或帧率无效')
    return Track(np.zeros(n,bool),np.zeros((n,4),'f'),np.zeros((n,729,2),'f'),
                 np.zeros((n,729,1),'f'),np.zeros(n,np.int32),float(fps),int(width),
                 int(height),mode,np.arange(n,dtype=np.float64)/fps)

def initialize(track,K):
    n=len(track)
    result=Take(**{f.name:copy.deepcopy(getattr(track,f.name)) for f in fields(Track)}, identity=np.zeros((n,253),'f'),
                expression=np.zeros((n,383),'f'), rotations=np.zeros((n,4,3),'f'),
                translation=np.zeros((n,3),'f'),K=np.broadcast_to(K,(n,3,3)).copy().astype('f'),
                interpolated=np.zeros(n,bool),meta={'variant':'head','version':'4.0','space':'camera XYZ right/down/forward, meters','rotation':'axis-angle radians','joints':['neck','head','left_eye','right_eye']})
    if isinstance(track,Take):
        for key in ('glr','landmark_indices','tracking','tracking_acceleration','glr_review','portable_crops','cut_frames'):
            if key in track.meta: result.source[key]=copy.deepcopy(track.meta[key])
    for key in ('glr','landmark_indices','tracking','tracking_acceleration','glr_review','portable_crops','cut_frames'):
        if key in result.source: result.meta[key]=result.source[key]
    if track.mode=='video':
        info=track.meta if isinstance(track,Take) else track.source
        for key in _VIDEO_SOURCE:
            if key in info:
                result.meta[key]=copy.deepcopy(info[key])
    return result

def repeat_template(take,frames=30,fps=30.):
    """Expand a valid still into a fresh timeline with no source-media binding."""
    if len(take)!=1 or not take.valid[0]:
        raise ValueError('请先选择一个有效的单帧角色或模板')
    if (isinstance(frames,(bool,np.bool_)) or not isinstance(frames,(int,np.integer))
            or not 1<=frames<=200000 or not np.isfinite(fps) or not 0<fps<=10000):
        raise ValueError('动画帧数或帧率无效')
    out=copy.copy(take)
    for f in fields(take):
        a=getattr(take,f.name)
        if isinstance(a,np.ndarray): setattr(out,f.name,np.repeat(a,frames,axis=0))
    out.mode='video'
    out.fps=float(fps)
    out.times=np.arange(frames,dtype=np.float64)/out.fps
    out.shots.fill(0)
    out.interpolated.fill(False)
    out.source={}
    out.meta=copy.deepcopy(take.meta)
    for key in (*_VIDEO_SOURCE,'hold_analysis','glr_review','portable_crops','tracking_acceleration','shot_repairs',
                'initial_analysis','refinement','cut_frames'):
        out.meta.pop(key,None)
    out.meta.update(edited=True,generated_timeline=True)
    return out

@contextmanager
def atomic(path):
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    fd,tmp=tempfile.mkstemp(suffix=path.suffix,dir=path.parent)
    os.close(fd)
    try:
        yield Path(tmp)
        os.replace(tmp,path)
    finally:
        Path(tmp).unlink(missing_ok=True)

SHAPES={'boxes':(4,),'points':(729,2),'sigmas':(729,1),'valid':(),'shots':(),'times':(),
        'identity':(253,),'expression':(383,),'rotations':(4,3),'translation':(3,),
        'K':(3,3),'interpolated':()}
TRACK_SHAPES={k:SHAPES[k] for k in ('boxes','points','sigmas','valid','shots','times')}

def _validate_track(t,shapes):
    if not (type(t.fps) in (int,float) and type(t.width) is type(t.height) is int and
            0<len(t)<=200000 and 0<t.fps<=10000 and 0<t.width<=65535 and 0<t.height<=65535):
        raise ValueError('工程尺寸、帧数或帧率超出范围')
    if t.mode not in ('batch','multi','video','manual') or not isinstance(t.source,dict):
        raise ValueError('工程跟踪模式或来源无效')
    for name,shape in shapes.items():
        a=getattr(t,name)
        kind='b' if name in ('valid','interpolated') else ('iu' if name=='shots' else 'f')
        if (a.shape!=(len(t),)+shape or a.dtype.kind not in kind or a.dtype.itemsize>8
                or any(not np.isfinite(a[i:i+4096]).all() for i in range(0,len(t),4096))):
            raise ValueError('工程数据损坏：'+name)
    if ((t.times[1:]<t.times[:-1]).any() or (t.mode=='video' and (t.times[1:]==t.times[:-1]).any())
            or (t.shots[1:]<t.shots[:-1]).any() or (t.shots<0).any()):
        raise ValueError('工程时间戳或镜头顺序无效')
    for info in (t.source,getattr(t,'meta',None)):
        if isinstance(info,dict) and 'cut_frames' in info:
            if (t.mode!='video' or not isinstance(info['cut_frames'],list)
                    or parse_cuts(info['cut_frames'],len(t))!=tuple(np.flatnonzero(t.shots[1:]!=t.shots[:-1])+1)):
                raise ValueError('工程指定的镜头首帧与实际镜头编号不一致')

def validate(t):
    _validate_track(t,SHAPES)
    if (not isinstance(t.meta,dict) or t.meta.get("version")!="4.0" or
            t.meta.get("variant")!="head" or t.meta.get("joints")!=['neck','head','left_eye','right_eye']):
        raise ValueError('工程不兼容当前 Head v4 或关节顺序不匹配')
    if (np.any(t.K[:,[0,1],[0,1]]<=0) or np.any(t.K[:,1,0]!=0) or not np.allclose(t.K[:,2],[0,0,1])):
        raise ValueError('工程相机无效')
    if 'source_first_frame' in t.meta:
        _=t.first_frame


def _headers(z,shapes):
    # Check all NPY declarations before allocating even the first track tensor.
    # A ZIP entry's byte count alone says nothing about the shape in its header.
    frames=None
    for key in ('manifest',*shapes):
        member=z.getinfo(key+'.npy')
        if member.flag_bits&1 or member.compress_type not in (zipfile.ZIP_STORED,zipfile.ZIP_DEFLATED):
            raise ValueError('不支持加密工程或该工程的压缩方式')
        with z.open(member) as stream:
            fmt=np.lib.format
            version=fmt.read_magic(stream)
            if version==(1,0):
                shape,_,dtype=fmt.read_array_header_1_0(stream)
            elif version==(2,0):
                shape,_,dtype=fmt.read_array_header_2_0(stream)
            else:
                raise ValueError('工程数组版本不兼容')
            if key=='manifest':
                valid=not shape and dtype.kind in 'SU'
            else:
                kind='b' if key in ('valid','interpolated') else ('iu' if key=='shots' else 'f')
                if frames is None and shape:
                    frames=shape[0]
                valid=(type(frames) is int and 0<frames<=200000 and shape==(frames,)+shapes[key]
                       and dtype.kind in kind and 0<dtype.itemsize<=8)
            if not valid or member.file_size!=stream.tell()+math.prod(shape)*dtype.itemsize:
                raise ValueError('工程数组规格或长度错误：'+key)


def _nonfinite(_):
    raise ValueError('工程清单含非有限数值')

def _read_numeric(path,shapes):
    """Reject unexpected entries before allocating arrays. Never unpickle user data."""
    expected={k+'.npy' for k in (*shapes,'manifest')}
    try:
        with (nullcontext(path) if hasattr(path,'read') else open(path,'rb')) as source:
            with zipfile.ZipFile(source) as z:
                if (len(z.infolist())!=len(expected) or set(z.namelist())!=expected
                        or z.getinfo('manifest.npy').file_size>32*1024**2
                        or sum(i.file_size for i in z.infolist())>3*1024**3):
                    raise ValueError('工程文件结构异常或过大')
                _headers(z,shapes)
            source.seek(0)
            with np.load(source,allow_pickle=False) as data:
                info=json.loads(data['manifest'].item(),parse_constant=_nonfinite)
                if not isinstance(info,dict) or type(info.get('schema')) is not int or info.pop('schema')!=1:
                    raise ValueError('工程版本不兼容')
                arrays={k:data[k] for k in shapes}
        return info,arrays
    except (zipfile.BadZipFile,zlib.error,EOFError,KeyError,TypeError,OverflowError,
            RecursionError,json.JSONDecodeError) as exc:
        raise ValueError('无法读取工程数据，请检查文件是否完整') from exc

def _save_numeric(path,doc,arrays):
    text=json.dumps(doc,ensure_ascii=False,allow_nan=False)
    # np.savez stores manifest as a scalar UTF-32 NPY array. Leave enough
    # room for all headers to meet the same limits as _read_numeric.
    manifest_bytes=4*len(text)+256
    if manifest_bytes>32*1024**2 or manifest_bytes+sum(a.nbytes+256 for a in arrays.values())>3*1024**3:
        raise ValueError('工程过大，请按镜头分段保存')
    with atomic(path) as tmp,tmp.open("wb") as f:
        np.savez_compressed(f,manifest=text,**arrays)

def save_track(path,track):
    _validate_track(track,TRACK_SHAPES)
    doc=dict(schema=1,kind='gnm-track',**{k:getattr(track,k) for k in ('fps','width','height','mode','source')})
    _save_numeric(path,doc,{k:getattr(track,k) for k in TRACK_SHAPES})

def load_track(path):
    info,arrays=_read_numeric(path,TRACK_SHAPES)
    if info.pop('kind',None)!='gnm-track' or set(info)!={'fps','width','height','mode','source'}:
        raise ValueError('请选择保存的 GNM 跟踪文件')
    track=Track(**info,**arrays)
    _validate_track(track,TRACK_SHAPES)
    return track

def save_take(path,take):
    validate(take)
    d={k:getattr(take,k) for k in SHAPES}
    doc={k:getattr(take,k) for k in ('fps','width','height','mode','meta')}
    _save_numeric(path,dict(schema=1,**doc),d)

def load_take(path):
    info,arrays=_read_numeric(path,SHAPES)
    if set(info)!={'fps','width','height','mode','meta'}:
        raise ValueError('工程清单字段缺失或不兼容')
    t=Take(**info,**arrays)
    validate(t)
    return t


def _check_curve_rows(curves, csv_output):
    """Never let a shortened channel array silently truncate an existing export."""
    if not isinstance(curves,dict):
        raise ValueError('曲线数据格式无效')
    if csv_output and any(k not in curves for k in ('values','names','times','fps','valid','rotations','translation')):
        raise ValueError('CSV 曲线缺少必要的通道、帧或姿态数据')
    # Older JSON summaries can carry timing only. Every supplied frame field
    # still has to agree, including optional shot, interpolation and ID arrays.
    layouts={'valid':((),),'times':((),),'frames':((),),'shots':((),),'interpolated':((),),
             'rotations':((4,3),(12,)),'translation':((3,),)}
    if 'values' in curves or 'names' in curves:
        names=curves.get('names')
        if (not isinstance(names,(list,tuple,np.ndarray)) or
                isinstance(names,np.ndarray) and names.ndim!=1 or not len(names) or
                any(not isinstance(x,str) or not x for x in names) or len(set(names))!=len(names)
                or 'values' not in curves):
            raise ValueError('曲线通道名称为空、重复或缺少通道数据')
        layouts['values']=((len(names),),)
    n=None
    for key, shapes in layouts.items():
        if key not in curves:
            continue
        data=curves[key]
        if data is None and key in ('interpolated','frames','shots'):
            continue
        if not isinstance(data,(tuple,list,np.ndarray)) or isinstance(data,np.ndarray) and not data.ndim:
            raise ValueError('曲线字段需要逐帧数据：'+key)
        if n is None:
            n=len(data)
        if not n or len(data)!=n:
            raise ValueError('曲线帧数不一致：'+key)
        for start in range(0,n,1024):
            block=np.asarray(data[start:start+1024])
            if (block.shape[1:] not in shapes or block.dtype.kind not in 'biuf' or
                    not np.isfinite(block).all()):
                raise ValueError('曲线数据维度或数值无效：'+key)
            if key in ('valid','interpolated') and not np.all((block==0)|(block==1)):
                raise ValueError('曲线状态值必须为 0 或 1：'+key)
    if n is None:
        raise ValueError('曲线没有可保存的逐帧数据')
    if 'fps' in curves:
        fps=curves['fps']
        if (not isinstance(fps,Real) or isinstance(fps,(bool,np.bool_)) or not 0<fps<math.inf):
            raise ValueError('曲线帧率无效')


def save_curves(path,curves):
    suffix=Path(path).suffix.lower()
    _check_curve_rows(curves,suffix=='.csv')
    with atomic(path) as p:
        if suffix=='.json':
            p.write_text(json.dumps(curves,ensure_ascii=False,allow_nan=False,indent=1),'utf8')
        elif suffix=='.csv':
            with p.open('w',encoding='utf-8-sig',newline='') as f:
                out=csv.writer(f)
                joints=['neck','head','left_eye','right_eye']
                out.writerow(['frame','seconds','fps','valid','interpolated','shot',*curves['names'],
                    *[j+'_'+a for j in joints for a in 'xyz'],'tx','ty','tz'])
                interpolated=curves.get('interpolated')
                shots=curves.get('shots')
                frames=curves.get('frames')
                for i,row in enumerate(curves['values']):
                    out.writerow([frames[i] if frames is not None else i,curves['times'][i],curves['fps'],int(curves['valid'][i]),
                        int(interpolated[i]) if interpolated is not None else 0,
                        shots[i] if shots is not None else 0,*row,
                        *np.asarray(curves['rotations'][i]).reshape(-1),*curves['translation'][i]])
        else: raise ValueError('仅支持 .json 或 .csv 曲线文件')

@lru_cache(maxsize=1)
def _reflection():
    return np.load(Path(__file__).with_name('mirror_v4.npy'),allow_pickle=False)

@lru_cache(maxsize=1)
def _mirror_vertices():
    index=np.load(Path(__file__).with_name('mirror_vertices.npy'),allow_pickle=False)
    if (index.shape!=(17821,) or index.dtype.kind!='u' or index.max()>=len(index)
            or not np.array_equal(index[index],np.arange(len(index)))):
        raise ValueError('左右顶点对应表损坏，请重新解压程序')
    return index

def _mirror_observations(t):
    # Keep sigma and point arrays paired. The v4 landmark set is not closed
    # under reflection, so reflect the vertex indices instead of permuting rows.
    for info in (t.meta,t.source):
        if 'landmark_indices' in info:
            index=_mirror_vertices()
            ids=np.asarray(info['landmark_indices'])
            if (ids.shape!=(729,) or ids.dtype.kind not in 'iu' or ids.min()<0 or ids.max()>=len(index)):
                raise ValueError('镜像需要有效的 Head v4 顶点索引')
            info['landmark_indices']=index[ids].tolist()
    # Missing frames and manual crops have no observation. Preserve their
    # zero sentinel rather than manufacturing a column of points at x=width.
    observed=np.any(t.points,axis=(1,2))
    np.subtract(t.width,t.points[:,:,0],out=t.points[:,:,0],where=observed[:,None])
    rows=np.flatnonzero(np.any(t.boxes,axis=1))
    t.boxes[rows[:,None],[0,2]]=t.width-t.boxes[rows[:,None],[2,0]]

def _fill(t,gap):
    if gap<=0: return
    indices=np.flatnonzero(t.valid)
    for i,j in zip(indices,indices[1:]):
        if j-i<=1 or j-i>gap+1 or t.shots[i]!=t.shots[j]: continue
        idx=np.arange(i+1,j)
        span=float(t.times[j]-t.times[i])
        if span<=0:
            raise ValueError('补帧需要递增的视频时间戳')
        fractions=(t.times[idx]-t.times[i])/span
        weights=fractions[:,None]
        for a in (t.expression,t.identity,t.translation,t.boxes):
            a[idx]=a[i]*(1-weights)+a[j]*weights
        # A failed prediction may still have the default camera, even when
        # both refined neighbours share an identical calibrated camera.
        if np.array_equal(t.K[i],t.K[j]):
            t.K[idx]=t.K[i]
        else:
            t.K[idx]=t.K[i]*(1-weights[...,None])+t.K[j]*weights[...,None]
        for k in range(4):
            t.rotations[idx,k]=Slerp([0.,1.],Rotation.from_rotvec(t.rotations[[i,j],k]))(fractions).as_rotvec()
        t.points[idx]=0
        t.sigmas[idx]=0
        t.interpolated[idx]=True
        t.valid[idx]=True
        t.meta['edited']=True

def _filter(t,radius):
    """Apply the same Gaussian and chordal rotation means in bounded windows."""
    if radius<=0: return
    valid=np.flatnonzero(t.valid)
    if len(valid)<2: return
    split=np.flatnonzero((np.diff(valid)!=1)|(np.diff(t.shots[valid])!=0))+1
    sigma=max(.8,radius/2)
    for ids in np.split(valid,split):
        if len(ids)<2: continue
        first,end=int(ids[0]),int(ids[-1])+1
        times=t.times[first:end]
        # Blend by elapsed time within the selected frame radius on VFR media.
        fixed=np.allclose(np.diff(times)*t.fps,1.,rtol=1e-7,atol=1e-7)
        carry=None
        for i in range(first,end,128):
            j=min(i+128,end)
            lo,hi=max(first,i-radius),min(j+radius,end)
            dt=np.arange(lo,hi)[None,:]-np.arange(i,j)[:,None]
            elapsed=dt if fixed else (t.times[lo:hi][None,:]-t.times[i:j,None])*t.fps
            w=np.exp(-.5*(elapsed/sigma)**2)
            w[np.abs(dt)>radius]=0.
            w/=w.sum(axis=1,keepdims=True)
            # Rotation.mean uses the largest eigenvector of sum(w * q q').
            # The outer product is invariant under the quaternion sign flip.
            q=Rotation.from_rotvec(t.rotations[i:hi].reshape(-1,3)).as_quat()
            moments=(q[:,:,None]*q[:,None,:]).reshape(hi-i,-1)
            source=np.column_stack((t.expression[i:hi],t.translation[i:hi],moments))
            if carry is not None:
                source=np.vstack((carry,source))
            # Only this many original rows are needed after writing a block.
            carry=source[max(0,j-lo-radius):j-lo].copy()
            mean=w@source
            original=t.expression[i:j]
            delta=mean[:,:383]-original
            # Attenuate smoothing at rapid expression changes (blink, plosive).
            original+=delta/(1+(delta/.25)**2)
            t.translation[i:j]=mean[:,383:386]
            top=np.linalg.eigh(mean[:,386:].reshape(-1,4,4))[1][:,:,-1]
            t.rotations[i:j]=Rotation.from_quat(top).as_rotvec().reshape(-1,4,3)

def edit(target,driver=None,strength=1.,smooth=0,pose=True,eyes=True,mirror=False,neutral=None,gap=0,
         *,translation=None,eye_strength=None,gaze_x=0.,gaze_y=0.,
         head_yaw=0.,head_pitch=0.,head_roll=0.):
    """Return a fresh track. Retargeting preserves the target's head shape."""
    if translation is None: translation=pose
    if eye_strength is None: eye_strength=strength
    if not np.isfinite([strength,eye_strength,gaze_x,gaze_y,head_yaw,head_pitch,head_roll]).all():
        raise ValueError("强度和旋转角必须为有限数值")
    if int(smooth)<0 or int(gap)<0: raise ValueError("平滑与补帧数不能是负值")
    t=copy.deepcopy(driver if driver is not None else target)
    if driver is not None:
        ids=np.flatnonzero(target.valid)
        if not len(ids): raise ValueError("目标角色缺少有效帧")
        anchor=ids[0]
        t.identity[:]=target.identity[anchor]
        t.meta['retargeted']=True
    if t.mode=='video': _fill(t,int(gap))
    if neutral is not None and int(neutral)>=0:
        k=int(neutral)
        if k>=len(t) or not t.valid[k]: raise ValueError('中性帧无效')
        t.expression-=t.expression[k].copy()
    t.expression*=float(strength)
    t.rotations[:,2:]*=float(eye_strength)
    if mirror:
        t.expression[:]=t.expression@_reflection()
        t.rotations[:,:,[1,2]]*=-1
        t.rotations[:,[2,3]]=t.rotations[:,[3,2]]
        t.translation[:,0]*=-1
        t.K[:,0,2]=t.width-t.K[:,0,2]
        t.K[:,0,1]*=-1
        _mirror_observations(t)
        t.meta['mirrored']=not t.meta.get('mirrored',False)
    if smooth and t.mode=='video': _filter(t,min(int(smooth),120))
    if not pose or not translation:
        base=anchor if driver is not None else (int(np.argmax(target.valid)))
        if not pose:
            t.rotations[:,:2]=target.rotations[base,:2]
        if not translation:
            t.translation[:]=target.translation[base]
            t.K[:]=target.K[base]
            t.width,t.height=target.width,target.height
    if not eyes: t.rotations[:,2:]=0
    # Apply camera-space head rotation and local eye rotations as rotations,
    # not component-wise offsets in an axis-angle representation near ±pi.
    if head_yaw or head_pitch or head_roll:
        delta=Rotation.from_euler('yxz',[-head_yaw,head_pitch,head_roll],degrees=True)
        t.rotations[:,0]=(delta*Rotation.from_rotvec(t.rotations[:,0])).as_rotvec()
    if gaze_x or gaze_y:
        delta=Rotation.from_euler('xyz',[gaze_y,gaze_x,0],degrees=True)
        eyes_now=Rotation.from_rotvec(t.rotations[:,2:].reshape(-1,3))
        t.rotations[:,2:]=(delta*eyes_now).as_rotvec().reshape(-1,2,3)
    if (driver is not None or mirror or strength!=1 or smooth or not pose or not eyes or
            neutral is not None or not translation or eye_strength!=1 or gaze_x or gaze_y
            or head_yaw or head_pitch or head_roll):
        t.meta['edited']=True
    return t
