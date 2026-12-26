
// Optional SM120 GMR accelerator. Either the original ABI 4 DLL or this
// module's ABI 4 exports own the FP32 graph and its model allocation. The
// optional Tensor Core graph shares that arena under CudaBackend.lock.
// Never alter mapped host weights or global CUDA flags.
#define GNM_FUSED_GMR 1
#include "kernels.cu"
#include <cuda_fp16.h>
#include <cstddef>

namespace {
constexpr int kLayers = 164;
constexpr int kPatchLimit = 65536;
constexpr size_t kScratch = 4096 * 1024 * sizeof(float);
constexpr size_t kReserve = 256ull << 20;
static_assert(sizeof(void*)==8 && offsetof(Context,base)==0 &&
              offsetof(Context,capacity)==40 && offsetof(Context,device)==48,
              "Unexpected native FP32 context layout");

struct Layer {
    int offset, rows, k, fixes, first;
    unsigned* corrections;
    size_t bytes() const { return size_t(rows) * k * sizeof(float); }
};
struct Acceleration {
    Context active;
    Layer layers[kLayers] = {};
    bool selected[kLayers] = {};
    bool packed = false;
    bool fused = false;
    unsigned* corrections = nullptr;
    uint2* patches = nullptr;
    unsigned* counts = nullptr;
    uint4* work = nullptr;
    float* verify = nullptr;
    cudaGraphExec_t forward = nullptr;
    cudaGraphExec_t reverse = nullptr;
    size_t extra = 0;

};
bool eligible(const Command& q) {
    const int* p=q.p;
    return q.op==26 && q.c>=0 && !p[6] && p[7] && p[3]==1 && !p[8] &&
           ((q.a|q.b)&3)==0 && (p[0]==326||p[0]==327) &&
           ((p[1]==1024 && (p[2]==1024||p[2]==4096))||(p[1]==4096 && p[2]==1024));
}
bool use_tensor(int layer,const Command& q) {
    // Keep the first two blocks and the final 327-row heads in native FP32.
    return layer>=12 && layer<144 && q.p[0]==326;
}
cudaError_t validate(Acceleration* t,const Command* commands,int count,bool init) {
    // Check *both* camera signatures before using packed weights. Reject
    // unrecognised layouts, overlapping constants or other reads of a B tile.
    if(!commands || (count!=1654 && count!=1706))return cudaErrorInvalidValue;
    int index=0;
    for(int i=0;i<count;++i) {
        const Command& q=commands[i];
        if(!eligible(q))continue;
        if(index==kLayers || q.b<0 || q.a<0 || q.out<0 || (q.out&1) ||
           q.size!=q.p[0]*q.p[1] ||
           (size_t(q.b)+q.p[1]*q.p[2])*4>t->active.capacity)return cudaErrorInvalidValue;
        Layer& l=t->layers[index];
        if(init){
            l.offset=q.b; l.rows=q.p[1]; l.k=q.p[2];
            t->selected[index]=use_tensor(index,q);
        }
        if(l.offset!=q.b||l.rows!=q.p[1]||l.k!=q.p[2])return cudaErrorInvalidValue;
        if(t->selected[index]){
            const int lo=l.offset,hi=lo+l.rows*l.k;
            for(int j=0;j<count;++j){
                const auto& r=commands[j];
                if((r.a>=lo&&r.a<hi)||(r.c>=lo&&r.c<hi)||(r.out>=lo&&r.out<hi)||
                   (j!=i&&r.b>=lo&&r.b<hi))return cudaErrorInvalidValue;
            }
        }
        ++index;
    }
    return index==kLayers ? cudaSuccess : cudaErrorInvalidValue;
}

__device__ __forceinline__ unsigned pair_bits(__half2 x) {
    return unsigned(__half_as_ushort(__low2half(x))) | (unsigned(__half_as_ushort(__high2half(x)))<<16);
}
__device__ __forceinline__ float2 pair_float(unsigned bits) {
    return __half22float2(__halves2half2(__ushort_as_half(bits&65535),__ushort_as_half(bits>>16)));
}
__device__ __forceinline__ void split(float2 v,unsigned& hi,unsigned& lo) {
    __half2 h=__floats2half2_rn(v.x,v.y);
    float2 f=__half22float2(h);
    hi=pair_bits(h);
    lo=pair_bits(__floats2half2_rn((v.x-f.x)*2048.f,(v.y-f.y)*2048.f));
}
__device__ __forceinline__ float2 combine(unsigned hi,unsigned lo) {
    float2 h=pair_float(hi),l=pair_float(lo);
    return make_float2(__fmaf_rn(l.x,1.f/2048.f,h.x),__fmaf_rn(l.y,1.f/2048.f,h.y));
}
// Store signed differences in float bit patterns, not rounded residuals.
// Rare values outside [-8,7] are restored by exact bit replacement.
__device__ __forceinline__ unsigned record_delta(float x,float y,int pos,unsigned* counts,
                                                uint2* patches,int layer){
    int diff=int(__float_as_uint(x)-__float_as_uint(y));
    if(diff>=-8 && diff<=7)return unsigned(diff)&15u;
    unsigned index=atomicAdd(counts,1u);
    if(index<kPatchLimit)patches[index]=make_uint2(pos,__float_as_uint(x));
    atomicAdd(counts+layer+1,1u);
    return 0;
}
__device__ __forceinline__ unsigned record_pair(float2 v,unsigned hi,unsigned lo,int pos,
                                               unsigned* counts,uint2* patches,int layer){
    float2 z=combine(hi,lo);
    unsigned l=record_delta(v.x,z.x,pos,counts,patches,layer);
    unsigned h=record_delta(v.y,z.y,pos+1,counts,patches,layer);
    return l|(h<<4);
}
// A lane packs four pairs from a 16x16 tile, ready for two mma.m16n8k16
// instructions. The final dynamic A block is explicitly padded with zeroes.
template<bool RECORD>
__global__ void pack(uint4* __restrict__ out,const float* __restrict__ x,int rows,int k,
                     unsigned* delta=nullptr,unsigned* counts=nullptr,uint2* patches=nullptr,int layer=0){
    const int id=blockIdx.x*128+threadIdx.x,tile=id>>5,lane=id&31;
    int r=(tile/(k/16))*16+(lane>>2);
    int col=(tile%(k/16))*16+(lane&3)*2;
    int base=r*k+col;
    uint4 hi,lo;
    float2 a0=make_float2(0,0),a1=a0,a2=a0,a3=a0;
    if(r<rows){
        a0=*reinterpret_cast<const float2*>(x+base);
        a2=*reinterpret_cast<const float2*>(x+base+8);
    }
    if(r+8<rows){
        a1=*reinterpret_cast<const float2*>(x+base+8*k);
        a3=*reinterpret_cast<const float2*>(x+base+8*k+8);
    }
    split(a0,hi.x,lo.x); split(a1,hi.y,lo.y); split(a2,hi.z,lo.z); split(a3,hi.w,lo.w);
    out[tile*64+lane]=hi;
    out[tile*64+lane+32]=lo;
    if constexpr(RECORD){
        unsigned d=record_pair(a0,hi.x,lo.x,base,counts,patches,layer);
        d|=record_pair(a1,hi.y,lo.y,base+8*k,counts,patches,layer)<<8;
        d|=record_pair(a2,hi.z,lo.z,base+8,counts,patches,layer)<<16;
        d|=record_pair(a3,hi.w,lo.w,base+8*k+8,counts,patches,layer)<<24;
        delta[id]=d;
    }
}
__device__ __forceinline__ uint2 corrected(unsigned hi,unsigned lo,unsigned d){
    float2 v=combine(hi,lo);
    unsigned dx=((d&15u)^8u)-8u,dy=(((d>>4)&15u)^8u)-8u;
    return make_uint2(__float_as_uint(v.x)+dx,__float_as_uint(v.y)+dy);
}
__global__ void unpack(float* __restrict__ x,const uint4* __restrict__ in,
                       const unsigned* __restrict__ delta,int k){
    const int id=blockIdx.x*128+threadIdx.x,tile=id>>5,lane=id&31;
    int base=((tile/(k/16))*16+(lane>>2))*k+(tile%(k/16))*16+(lane&3)*2;
    uint4 hi=in[tile*64+lane],lo=in[tile*64+lane+32];
    unsigned d=delta[id];
    auto p=reinterpret_cast<uint2*>(x+base);
    p[0]=corrected(hi.x,lo.x,d);
    p[4*k]=corrected(hi.y,lo.y,d>>8);
    p[4]=corrected(hi.z,lo.z,d>>16);
    p[4*k+4]=corrected(hi.w,lo.w,d>>24);
}
__global__ void correct(float* x,const uint2* patches,int count){
    int i=blockIdx.x*128+threadIdx.x;
    if(i<count)x[patches[i].x]=__uint_as_float(patches[i].y);
}
__global__ void verify_exact(const float* a,const float* b,unsigned* error){
    int i=blockIdx.x*256+threadIdx.x;
    if(__float_as_uint(a[i])!=__float_as_uint(b[i]))atomicExch(error,1u);
}

__device__ __forceinline__ void mma8(float4& d,uint4 a,unsigned b0,unsigned b1){
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d.x),"+f"(d.y),"+f"(d.z),"+f"(d.w)
                 : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1));
}
__device__ __forceinline__ void mma16(float4& d,float4& e,uint4 a,uint4 b){
    mma8(d,a,b.x,b.z); mma8(e,a,b.y,b.w);
}
__device__ __forceinline__ void prefetch(uint4* shared,const uint4* a,const uint4* b,
                                         int r,int c,int kk,int h){
    const int lane=threadIdx.x;
    const int i=((lane>>6)*kk+h)*64+(lane&63);
    const uint4* pa=a+r*kk*64+i;
    const uint4* pb=b+c*kk*64+i;
    unsigned addr=static_cast<unsigned>(__cvta_generic_to_shared(shared+lane));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"::"r"(addr),"l"(pa):"memory");
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"::"r"(addr+2048),"l"(pb):"memory");
    asm volatile("cp.async.commit_group;\n":::"memory");
}
__global__ void project(float* __restrict__ y,const uint4* __restrict__ a,const uint4* __restrict__ b,
                        const float* __restrict__ bias,int m,int n,int k){
    __shared__ uint4 stage[3][256];
    int r0=blockIdx.y*2,c0=blockIdx.x*2,kk=k/16;
    int row=threadIdx.x>>6,col=(threadIdx.x>>5)&1,lane=threadIdx.x&31;
    float4 d[2]={},e[2]={};
    prefetch(stage[0],a,b,r0,c0,kk,0);
    #pragma unroll 4
    for(int h=0;h<kk;++h){
        prefetch(stage[(h+1)%3],a,b,r0,c0,kk,min(h+1,kk-1));
        asm volatile("cp.async.wait_group 1;\n":::"memory");
        __syncthreads();
        auto p=stage[h%3]+lane;
        uint4 ah=p[row*64],al=p[row*64+32],bh=p[(col+2)*64],bl=p[(col+2)*64+32];
        float4 high[2]={};
        // Fold the leading term into an ordinary FP32 sum every 16 inputs.
        // The scaled cross terms never perturb the leading accumulation.
        mma16(high[0],high[1],ah,bh);
        mma16(e[0],e[1],al,bh);
        mma16(e[0],e[1],ah,bl);
        #pragma unroll
        for(int i=0;i<2;++i){
            d[i].x+=high[i].x; d[i].y+=high[i].y;
            d[i].z+=high[i].z; d[i].w+=high[i].w;
        }
    }
    asm volatile("cp.async.wait_group 0;\n":::"memory");
    #pragma unroll
    for(int j=0;j<2;++j){
        int c=(c0+col)*16+j*8+(lane&3)*2;
        int r=(r0+row)*16+(lane>>2);
        float4 u=d[j],v=e[j];
        if(r<m)*reinterpret_cast<float2*>(y+r*n+c)=make_float2(
            __fmaf_rn(v.x,1.f/2048.f,u.x)+bias[c],__fmaf_rn(v.y,1.f/2048.f,u.y)+bias[c+1]);
        if(r+8<m)*reinterpret_cast<float2*>(y+(r+8)*n+c)=make_float2(
            __fmaf_rn(v.z,1.f/2048.f,u.z)+bias[c],__fmaf_rn(v.w,1.f/2048.f,u.w)+bias[c+1]);
    }
}

void restore_layer(Acceleration* t,const Layer& l,const uint4* packed,float* result){
    auto stream=t->active.stream;
    unpack<<<l.rows*l.k/1024,128,0,stream>>>(result,packed,l.corrections,l.k);
    if(l.fixes)correct<<<(l.fixes+127)/128,128,0,stream>>>(result,t->patches+l.first,l.fixes);
}

int prepare_corrections(Acceleration* t){
    auto stream=t->active.stream;
    size_t bytes=0;
    for(int i=0;i<kLayers;++i)if(t->selected[i])bytes+=t->layers[i].bytes()/8;
    if(!bytes)return int(cudaErrorInvalidValue);
    constexpr size_t counters=(kLayers+2)*sizeof(unsigned);
    t->extra=bytes+kPatchLimit*sizeof(uint2)+kScratch+counters;
    size_t free=0,total=0;
    CHECK(cudaMemGetInfo(&free,&total));
    if(free<t->extra+kScratch+kReserve)return int(cudaErrorMemoryAllocation);
    CHECK(cudaMalloc(&t->work,kScratch));
    CHECK(cudaMalloc(&t->verify,kScratch));
    CHECK(cudaMalloc(&t->counts,counters));
    CHECK(cudaMalloc(&t->patches,kPatchLimit*sizeof(uint2)));
    CHECK(cudaMalloc(&t->corrections,bytes));
    CHECK(cudaMemsetAsync(t->counts,0,counters,stream));
    auto delta=t->corrections;
    for(int i=0;i<kLayers;++i)if(t->selected[i]){
        auto& l=t->layers[i];
        l.corrections=delta;
        pack<true><<<l.rows*l.k/1024,128,0,stream>>>(t->work,t->active.base+l.offset,l.rows,l.k,
                                                    delta,t->counts,t->patches,i);
        delta+=l.rows*l.k/8;
    }
    unsigned counts[kLayers+2]={};
    CHECK(cudaMemcpyAsync(counts,t->counts,counters,cudaMemcpyDeviceToHost,stream));
    CHECK(cudaStreamSynchronize(stream));
    if(counts[0]>kPatchLimit)return int(cudaErrorInvalidValue);
    int first=0;
    // Validate all reconstructed words before allowing a single packed frame.
    // Original device storage is still intact throughout this pass.
    for(int i=0;i<kLayers;++i)if(t->selected[i]){
        auto& l=t->layers[i];
        l.first=first; l.fixes=int(counts[i+1]); first+=l.fixes;
        auto x=t->active.base+l.offset;
        pack<false><<<l.rows*l.k/1024,128,0,stream>>>(t->work,x,l.rows,l.k);
        restore_layer(t,l,t->work,t->verify);
        verify_exact<<<l.rows*l.k/256,256,0,stream>>>(t->verify,x,t->counts+kLayers+1);
    }
    unsigned failed=0;
    CHECK(cudaMemcpyAsync(&failed,t->counts+kLayers+1,sizeof(failed),cudaMemcpyDeviceToHost,stream));
    CHECK(cudaStreamSynchronize(stream));
    CHECK(cudaFree(t->verify)); t->verify=nullptr;
    if(failed || first!=int(counts[0]))return int(cudaErrorInvalidValue);
    return 0;
}

template<class Body>
cudaError_t make_graph(cudaStream_t stream,cudaGraphExec_t* out,Body body){
    cudaGraph_t graph=nullptr;
    auto status=cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal);
    if(status!=cudaSuccess)return status;
    status=body();
    auto end=cudaStreamEndCapture(stream,&graph);
    if(status==cudaSuccess)status=end;
    if(status==cudaSuccess)status=cudaGraphInstantiate(out,graph,0);
    if(graph)cudaGraphDestroy(graph);
    return status;
}
cudaError_t transform_graph(Acceleration* t,bool forward){
    auto stream=t->active.stream;
    return make_graph(stream,forward?&t->forward:&t->reverse,[&](){
        for(int i=0;i<kLayers;++i)if(t->selected[i]){
            auto& l=t->layers[i];
            float* x=t->active.base+l.offset;
            if(forward)pack<false><<<l.rows*l.k/1024,128,0,stream>>>(t->work,x,l.rows,l.k);
            else restore_layer(t,l,reinterpret_cast<const uint4*>(x),reinterpret_cast<float*>(t->work));
            auto code=cudaMemcpyAsync(x,t->work,l.bytes(),cudaMemcpyDeviceToDevice,stream);
            if(code!=cudaSuccess)return code;
        }
        return cudaPeekAtLastError();
    });
}
cudaError_t inference_graph(Acceleration* t,int slot,const Command* commands,int count){
    auto& ctx=t->active;
    return make_graph(ctx.stream,&ctx.executable[slot],[&](){
        int index=0;
        for(int i=0;i<count;++i){
            auto& q=commands[i];
            if(t->fused && emit_optimized(&ctx,commands,count,i,3)){
                auto code=cudaPeekAtLastError();
                if(code!=cudaSuccess)return code;
                continue;
            }
            if(!eligible(q)||!t->selected[index++]){
                auto code=emit(&ctx,q);
                if(code!=cudaSuccess)return code;
                continue;
            }
            int m=q.p[0],n=q.p[1],k=q.p[2];
            pack<false><<<352*k/1024,128,0,ctx.stream>>>(t->work,ctx.base+q.a,m,k);
            project<<<dim3(n/32,(m+31)/32),128,0,ctx.stream>>>(
                ctx.base+q.out,t->work,reinterpret_cast<const uint4*>(ctx.base+q.b),ctx.base+q.c,m,n,k);
        }
        return cudaPeekAtLastError();
    });
}
}  // namespace

GNM int gnm_tensor_supported(){
    int device=0,major=0,minor=0;
    CHECK(cudaGetDevice(&device));
    CHECK(cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,device));
    CHECK(cudaDeviceGetAttribute(&minor,cudaDevAttrComputeCapabilityMinor,device));
    return major==12 && minor==0?0:int(cudaErrorNoKernelImageForDevice);
}
GNM int gnm_tensor_select(Acceleration* t,int slot,const Command* commands,int count){
    if(!t || !commands || slot<0 || slot>=2)return int(cudaErrorInvalidValue);
    if(!t->active.executable[slot]){
        CHECK(validate(t,commands,count,false));
        CHECK(inference_graph(t,slot,commands,count));
    }
    t->active.slot=slot;
    return 0;
}
GNM int gnm_tensor_create_v2(Acceleration** out,const Context* owner,size_t capacity,
                             int slot,const Command* commands,int count,int fused){
    if(!out || !owner || !owner->base || owner->capacity!=capacity || !commands ||
       (fused!=0 && fused!=1) ||
       !owner->stream || slot<0 || slot>=2 || !owner->executable[slot])return int(cudaErrorInvalidValue);
    int device;
    CHECK(cudaGetDevice(&device));
    if(device!=owner->device)return int(cudaErrorInvalidDevice);
    cudaPointerAttributes ptr{};
    CHECK(cudaPointerGetAttributes(&ptr,owner->base));
    if(ptr.type!=cudaMemoryTypeDevice || ptr.device!=device)return int(cudaErrorInvalidDevicePointer);
    auto t=new(std::nothrow) Acceleration;
    if(!t)return int(cudaErrorMemoryAllocation);
    *out=t;
    t->fused=fused!=0;
    t->active.base=owner->base;
    t->active.capacity=owner->capacity;
    t->active.device=device;
    CHECK(validate(t,commands,count,true));
    CHECK(cudaStreamCreateWithFlags(&t->active.stream,cudaStreamNonBlocking));
    int rc=prepare_corrections(t);
    if(rc)return rc;
    CHECK(transform_graph(t,true));
    CHECK(transform_graph(t,false));
    return gnm_tensor_select(t,slot,commands,count);
}
GNM size_t gnm_tensor_bytes(const Acceleration* t){return t?t->extra:0;}
GNM int gnm_tensor_run(Acceleration* t,int count,int inputs,const int* offsets,
                       const int* sizes,void** data){
    int device;
    CHECK(cudaGetDevice(&device));
    if(!t || device!=t->active.device)return int(cudaErrorInvalidDevice);
    if(!t->packed){
        CHECK(cudaGraphLaunch(t->forward,t->active.stream));
        t->packed=true;
    }
    return gnm_run(&t->active,count,inputs,offsets,sizes,data);
}
GNM int gnm_tensor_restore(Acceleration* t){
    if(!t || !t->packed)return 0;
    int device;
    CHECK(cudaGetDevice(&device));
    if(device!=t->active.device)return int(cudaErrorInvalidDevice);
    CHECK(cudaGraphLaunch(t->reverse,t->active.stream));
    CHECK(cudaStreamSynchronize(t->active.stream));
    t->packed=false;
    return 0;
}
// Destroying a packed accelerator discards the FP32 owner as well. If its
// owner must stay alive, Python first calls restore and checks the result.
GNM void gnm_tensor_destroy(Acceleration* t){
    if(!t)return;
    int prior=-1;
    cudaGetDevice(&prior);
    auto& ctx=t->active;
    if(prior!=ctx.device&&ctx.device>=0)cudaSetDevice(ctx.device);
    if(ctx.stream)cudaStreamSynchronize(ctx.stream);
    for(auto g:ctx.executable)if(g)cudaGraphExecDestroy(g);
    if(t->forward)cudaGraphExecDestroy(t->forward);
    if(t->reverse)cudaGraphExecDestroy(t->reverse);
    if(t->work)cudaFree(t->work);
    if(t->verify)cudaFree(t->verify);
    if(t->corrections)cudaFree(t->corrections);
    if(t->patches)cudaFree(t->patches);
    if(t->counts)cudaFree(t->counts);
    if(ctx.stream)cudaStreamDestroy(ctx.stream);
    if(prior!=ctx.device && prior>=0)cudaSetDevice(prior);
    delete t;
}

