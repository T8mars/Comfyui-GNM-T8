"""Compile only the pinned static FP32 GNM v4 FlatBuffers, without changing the model.

Addresses are 32-bit offsets in units of four bytes. The immutable file is copied
once with small alignment gaps on the device. Lifetimes of reshape aliases are merged before
placing reusable intermediate buffers. All validation precedes CUDA graph capture.
"""
from __future__ import annotations

from collections import defaultdict
import math

import numpy as np
from ai_edge_litert import schema_py_generated as schema

from .._google.prediction.predictors.backends.base import ArraySpec

_NAMES={value:key for key,value in vars(schema.BuiltinOperator).items() if key.isupper()}
_OPTS={value:key for key,value in vars(schema.BuiltinOptions).items() if key[0].isupper()}
_SIMPLE=('CAST','ADD','SUB','MUL','DIV','MINIMUM','MAXIMUM','LESS_EQUAL','LESS','GREATER_EQUAL',
         'SELECT','ABS','SIGN','EXP','RSQRT','SIN','COS','NEG','SQUARE','LOG','RELU','GELU')
_DTYPES={schema.TensorType.FLOAT32:np.dtype('float32'),schema.TensorType.UINT8:np.dtype('uint8'),
         schema.TensorType.INT32:np.dtype('int32'),schema.TensorType.BOOL:np.dtype('bool')}


def require(condition, issue='尺寸不兼容'):
    if not condition:
        raise ValueError('CUDA 模型图'+issue+'，请校验本地 v4 模型')


def shape(t):
    dims=tuple(map(int,t.ShapeAsNumpy())) if t.ShapeLength() else ()
    require(len(dims)<=4 and all(k>0 for k in dims))
    return dims


def spec(graph, entry):
    t=graph.Tensors(entry.TensorIndex())
    return ArraySpec(shape=shape(t),dtype=_DTYPES[t.Type()])


def signatures(model):
    result={}
    for i in range(model.SignatureDefsLength()):
        s=model.SignatureDefs(i)
        g=model.Subgraphs(s.SubgraphIndex())
        def entries(get,n):
            return {get(j).Name().decode():(get(j).TensorIndex(),spec(g,get(j))) for j in range(n)}
        result[s.SignatureKey().decode()]=(s.SubgraphIndex(), entries(s.Inputs,s.InputsLength()),
                                           entries(s.Outputs,s.OutputsLength()))
    require(result,'缺少签名')
    return result


def _option(op):
    name=_OPTS.get(op.BuiltinOptionsType())
    if not name or name=='NONE':
        return None
    o=getattr(schema,name)()
    table=op.BuiltinOptions()
    o.Init(table.Bytes,table.Pos)
    return o


def _strides(dims):
    return tuple(math.prod(dims[i+1:]) for i in range(len(dims)))


def _pad(seq,value):
    return (value,)*(4-len(seq))+tuple(seq)


def _broadcast(dims,target):
    x,y=_pad(dims,1),_pad(target,1)
    require(all(i==1 or i==j for i,j in zip(x,y)), '广播形状不匹配')
    if x==y:
        return 0,(0,)*4
    if math.prod(x)==1:
        return 1,(0,)*4
    if x[:-1]==y[:-1] and x[-1]==1:
        return -y[-1],(0,)*4
    if x[:-1]==(1,1,1):
        return x[-1],(0,)*4
    return -1,tuple(0 if n==1 else s for n,s in zip(x,_strides(x)))


class Arena:
    def __init__(self,size):
        self.limit=(size+255)//256*64
        self.free=[]

    def allocate(self,count):
        count=(count+63)//64*64
        block=min((item for item in self.free if item[0]>=count),default=None)
        if block is None:
            pos=self.limit
            self.limit+=count
            require(self.limit<2**31,'显存索引越界')
        else:
            self.free.remove(block)
            full,pos=block
            if full>count:
                self.free.append((full-count,pos+count))
        return pos

    def release(self,pos,count):
        self.free.append(((count+63)//64*64,pos))
        merged=[]
        for size,offset in sorted(self.free,key=lambda block:block[1]):
            if merged and merged[-1][1]+merged[-1][0]==offset:
                old,start=merged.pop()
                merged.append((old+size,start))
            else:
                merged.append((size,offset))
        self.free=merged


def upload_layout(size, constants, alignment=16):
    """Insert device-only padding before large weight matrices.

    Each source byte appears in one transfer. No host copy, no model edits,
    no additional persistent weights. Only split at tensor boundaries that
    do not overlap a preceding constant. Positions and lengths are in bytes,
    command addresses are in float elements.
    """
    require(size>0 and alignment in (4,16,32,64,128,256))
    ranges=[]
    addresses={}
    start=padding=high=0
    for pos,end,idx,align in sorted(constants):
        require(0<=pos<end<=size and pos%4==0)
        extra=(-(pos+padding))%alignment
        if align and extra and pos>=high:
            if start<pos:
                ranges.append((start,start+padding,pos-start))
            start=pos
            padding+=extra
        addresses[idx]=(pos+padding)//4
        high=max(high,end)
    ranges.append((start,start+padding,size-start))
    require(size+padding<4*(2**31))
    return np.asarray(ranges,dtype=np.uint64),addresses,size+padding


class Plan:
    """All NumPy views over model bytes stay local to construction."""
    def __init__(self,model,file,signature,*,landmark_stem=False):
        idx,self.inputs,self.outputs=signature
        g=model.Subgraphs(idx)
        count=g.TensorsLength()
        sizes=self.sizes=[shape(g.Tensors(i)) for i in range(count)]
        constants=[]
        self.code=[]
        self.address={-1:-1}
        self.params={}
        base=np.frombuffer(file,np.uint8,count=1).ctypes.data
        for i,dims in enumerate(sizes):
            tensor=g.Tensors(i)
            buf=model.Buffers(tensor.Buffer())
            if buf.DataLength():
                offset=buf.DataAsNumpy().ctypes.data-base
                length=buf.DataLength()
            elif buf.Size():
                offset,length=buf.Offset(),buf.Size()
            else:
                continue
            dtype=_DTYPES[tensor.Type()]
            require(offset>=0 and offset%4==0 and length==math.prod(dims)*dtype.itemsize
                    and offset+length<=len(file),'权重布局不匹配')
            constants.append((int(offset),int(offset+length),i,
                              dtype==np.float32 and len(dims)==2 and min(dims)>=1024))
            if dtype==np.int32:
                self.params[i]=tuple(map(int,np.frombuffer(file,dtype,math.prod(dims),offset)))

        self.upload,offsets,storage=upload_layout(len(file),constants)
        self.address.update(offsets)
        self.arena=Arena(storage)
        # All operators use distinct SSA outputs except zero-cost reshape aliases.
        aliases=list(range(count))
        ops=[]
        last={}
        stop=g.OperatorsLength()
        if landmark_stem:
            # The verified Edge XXS v4 graph has a single live feature
            # between the convolutional encoder and its first layer norm.
            require(stop==577 and idx==0 and tuple(self.inputs)==('image',)
                    and tuple(self.outputs)==('feature',) and self.outputs['feature'][0]==390
                    and sizes[390]==(1,100,256) and int(g.Operators(72).Outputs(0))==390)
            stop=73
        for i in range(stop):
            op=g.Operators(i)
            name=_NAMES[model.OperatorCodes(op.OpcodeIndex()).BuiltinCode()]
            src=tuple(map(int,op.InputsAsNumpy()))
            dst=tuple(map(int,op.OutputsAsNumpy()))
            if name=='RESHAPE':
                require(math.prod(sizes[src[0]])==math.prod(sizes[dst[0]]))
                aliases[dst[0]]=aliases[src[0]]
            for t in src:
                if t>=0:
                    last[aliases[t]]=i
            ops.append((name,src,dst))
        for t,_ in self.outputs.values():
            last[aliases[t]]=len(ops)
        drops=defaultdict(list)
        for index,i in last.items():
            if index not in self.address:
                drops[i].append(index)
        for t,_ in self.inputs.values():
            self.address[t]=self.arena.allocate(math.prod(sizes[t]))
        for i,(name,src,dst) in enumerate(ops):
            if name=='RESHAPE':
                self.address[dst[0]]=self.address[src[0]]
            else:
                for t in dst:
                    self.address[t]=self.arena.allocate(math.prod(sizes[t]))
                self.emit(name,src,dst,_option(g.Operators(i)))
            for t in drops[i]:
                self.arena.release(self.address[t],math.prod(sizes[t]))
        if landmark_stem:
            for cmd in self.code:
                if cmd[0]==25:
                    cmd[0]=28
                elif cmd[0]==26 and cmd[4]!=-1:
                    require(cmd[9]==1 and cmd[12:14]==[0,1],'定位卷积布局不匹配')
                    cmd[0]=27
            require(sum(c[0]==27 for c in self.code)==33 and sum(c[0]==28 for c in self.code)==16)
        self.commands=np.asarray(self.code,dtype=np.int32)
        self.capacity=self.arena.limit*4
        self.io=[self.address[t] for t,_ in (*self.inputs.values(),*self.outputs.values())]
        del self.params,self.sizes,self.code,self.address,self.arena

    def add(self,op,out,a,b,c,count,*args):
        row=[op,out,a,b,c,count,*args]
        require(len(row)<=24 and count>0 and out>=0 and a>=0)
        self.code.append(row+[0]*(24-len(row)))

    def move(self,target,source,dims,read=None,write=None):
        # Strides are in float elements. Offset is already adjusted to the slice origin.
        self.add(22,target,source,-1,-1,math.prod(dims),*_pad(dims,1),
                 *_pad(read or (),0),*_pad(write or (),0),int(read is not None),int(write is not None))

    def emit(self,name,src,dst,opt):
        sizes=self.sizes
        addr=self.address
        output=dst[0]
        y=addr[output]
        dims=sizes[output]
        num=math.prod(dims)
        a,b,c=([addr[i] for i in src]+[-1,-1])[:3]
        x=sizes[src[0]]
        activation=opt.FusedActivationFunction() if hasattr(opt,'FusedActivationFunction') else 0
        require(activation in (0,1),'不支持该激活函数')
        if name in _SIMPLE:
            if name=='GELU':
                require(opt.Approximate())
            if name=='SELECT':
                require(sizes[src[2]]==dims)
            kind_a,stride_a=_broadcast(x,dims)
            kind_b,stride_b=_broadcast(sizes[src[1]],dims) if b>=0 else (0,(0,)*4)
            self.add(_SIMPLE.index(name),y,a,b,c,num,activation,kind_a,kind_b,
                     *_pad(dims,1),*stride_a,*stride_b)
        elif name in ('MEAN','SOFTMAX'):
            if name=='MEAN':
                axis,=self.params[src[1]]
                require(axis%len(x)==len(x)-1 and num==math.prod(x[:-1]))
            else:
                require(opt.Beta()==1. and dims==x)
            self.add(23,y,a,-1,-1,num,math.prod(x[:-1]),x[-1],int(name=='SOFTMAX'))
        elif name=='TRANSPOSE':
            order=self.params[src[1]]
            require(tuple(x[i] for i in order)==dims)
            self.move(y,a,dims,read=tuple(_strides(x)[i] for i in order))
        elif name=='SLICE':
            start=self.params[src[1]]
            stride=_strides(x)
            require(all(0<=i<=s-o for s,o,i in zip(x,dims,start)))
            self.move(y,a+sum(i*j for i,j in zip(start,stride)),dims,read=stride)
        elif name=='SPLIT':
            axis,=self.params[src[0]]
            shape_in=sizes[src[1]]
            axis%=len(shape_in)
            stride=_strides(shape_in)
            require(shape_in[axis]==dims[axis]*len(dst))
            for k,t in enumerate(dst):
                self.move(addr[t],b+k*stride[axis]*dims[axis],dims,read=stride)
        elif name in ('CONCATENATION','PACK'):
            axis=opt.Axis()%len(dims)
            stride=_strides(dims)
            pos=0
            for t in src:
                mask=sizes[t]
                if name=='PACK':
                    mask=mask[:axis]+(1,)+mask[axis:]
                require(all(i==axis or z==dims[i] for i,z in enumerate(mask)))
                self.move(y+stride[axis]*pos,addr[t],mask,write=stride)
                pos+=mask[axis]
            require(pos==dims[axis])
        elif name=='BATCH_MATMUL':
            z=sizes[src[1]]
            ta,tb=opt.AdjX(),opt.AdjY()
            m,k=x[-2:][::-1] if ta else x[-2:]
            k2,n=z[-2:][::-1] if tb else z[-2:]
            batch,ba,bb=map(lambda t:math.prod(t[:-2]),(dims,x,z))
            require(k==k2 and dims[-2:]==(m,n) and ba in (1,batch) and bb in (1,batch))
            self.add(26,y,a,b,-1,num,m,n,k,batch,m*k if ba>1 else 0,n*k if bb>1 else 0,int(ta),int(tb),0)
        elif name in ('CONV_2D','DEPTHWISE_CONV_2D','FULLY_CONNECTED'):
            weights=sizes[src[1]]
            scratch=None
            if name!='FULLY_CONNECTED':
                _,h,w,ch=x
                _,kh,kw,_=weights
                _,oh,ow,n=dims
                sh,sw=opt.StrideH(),opt.StrideW()
                require(opt.DilationHFactor()==opt.DilationWFactor()==1)
                ph=pw=0
                if opt.Padding()==schema.Padding.SAME:
                    ph=max(0,(oh-1)*sh+kh-h)//2
                    pw=max(0,(ow-1)*sw+kw-w)//2
                args=(w,ch,kh,kw,oh,ow,h,sh,sw,ph,pw,activation)
                if name=='DEPTHWISE_CONV_2D':
                    require(n==ch and opt.DepthMultiplier()==1)
                    self.add(25,y,a,b,c,num,*args)
                    return
                m,k=oh*ow,kh*kw*ch
                require(weights==(n,kh,kw,ch))
                if (kh,kw,sh,sw)!=(1,1,1,1):
                    scratch=self.arena.allocate(m*k)
                    self.add(24,scratch,a,-1,-1,m*k,*args)
                    a=scratch
            else:
                n,k=weights
                m=num//n
                require(m*k==math.prod(x))
            self.add(26,y,a,b,c,num,m,n,k,1,0,0,0,1,activation)
            if scratch is not None:
                self.arena.release(scratch,m*k)
        else:
            raise ValueError('CUDA 算子不支持 '+name)
