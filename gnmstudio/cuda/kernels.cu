// GNM Studio | static FP32 inference kernels for the verified GNM v4 graphs.
// No changes to device-wide precision flags, default stream, or Torch state.
// Python checks the model hash, sizes, tensor strides and arena bounds first.
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cmath>
#include <cstdint>
#include <new>
#ifdef _WIN32
#define GNM extern "C" __declspec(dllexport)
#else
#define GNM extern "C" __attribute__((visibility("default")))
#endif

namespace {
struct Context {
    float* base = nullptr;
    cudaStream_t stream = nullptr;
    // GMR's two signatures have identical weight layout. Their graphs are
    // never launched concurrently, so they can also share scratch buffers.
    cudaGraphExec_t executable[2] = {};
    int slot = 0;
    size_t capacity = 0;
    int device = -1;
};
struct Command {
    int op, out, a, b, c, size, p[18];
};
struct Transfer {
    uint64_t source, target, bytes;
};
static_assert(sizeof(Transfer)==24, "Unexpected transfer layout");
static_assert(sizeof(Command) == 24 * sizeof(int), "Unexpected command layout");

__device__ __forceinline__ int index4(int i, const int* shape, const int* stride) {
    int idx = 0;
    #pragma unroll
    for (int k = 3; k > 0; --k) {
        idx += (i % shape[k]) * stride[k];
        i /= shape[k];
    }
    return idx + i * stride[0];
}

__device__ __forceinline__ int broadcast(int i, int kind, const int* shape, const int* stride) {
    if (kind == 0) return i;
    if (kind == 1) return 0;
    if (kind > 1) return i % kind;
    if (kind < -1) return i / (-kind);
    return index4(i,shape,stride);
}

__global__ void pointwise(float* y, const float* a, const float* b, const float* c, Command q) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= q.size) return;
    if (q.op == 0) {
        y[i] = reinterpret_cast<const unsigned char*>(a)[i];
        return;
    }
    const int* p = q.p;
    float x = a[broadcast(i,p[1],p+3,p+7)];
    float z = b ? b[broadcast(i,p[2],p+3,p+11)] : 0.f;
    float v;
    switch(q.op) {
        case 1: v = x + z; break;
        case 2: v = x - z; break;
        case 3: v = x * z; break;
        case 4: v = x / z; break;
        case 5: v = fminf(x,z); break;
        case 6: v = fmaxf(x,z); break;
        case 7: v = (x <= z); break;
        case 8: v = (x < z); break;
        case 9: v = (x >= z); break;
        case 10: v = (x != 0.f) ? z : c[i]; break;
        case 11: v = fabsf(x); break;
        case 12: v = (x > 0.f) - (x < 0.f); break;
        case 13: v = expf(x); break;
        case 14: v = rsqrtf(x); break;
        case 15: v = sinf(x); break;
        case 16: v = cosf(x); break;
        case 17: v = -x; break;
        case 18: v = x*x; break;
        case 19: v = logf(x); break;
        case 20: v = fmaxf(0.f,x); break;
        case 21: v = 0.5f*x*(1.f+tanhf(0.7978845608028654f*(x+0.044715f*x*x*x))); break;
        default: return;
    }
    y[i] = p[0] ? fmaxf(v,0.f) : v;
}

// Transpose, slice, split, concatenation and pack all reduce to strided moves.
__global__ void move4(float* y, const float* x, Command q) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < q.size) {
        const int* p = q.p;
        y[p[13] ? index4(i,p,p+8) : i] = x[p[12] ? index4(i,p,p+4) : i];
    }
}

template<bool Max>
__device__ __forceinline__ float reduce(float x, float* scratch) {
    int t = threadIdx.x;
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        float z = __shfl_down_sync(0xffffffff,x,d);
        x = Max ? fmaxf(x,z) : x+z;
    }
    if ((t&31)==0) scratch[t>>5] = x;
    __syncthreads();
    if (t < 32) {
        x = t < 8 ? scratch[t] : (Max ? -CUDART_INF_F : 0.f);
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            float z = __shfl_down_sync(0xffffffff,x,d);
            x = Max ? fmaxf(x,z) : x+z;
        }
        if (!t) scratch[0] = x;
    }
    __syncthreads();
    float result = scratch[0];
    __syncthreads();
    return result;
}

__global__ void row_reduce(float* y, const float* a, int cols, int softmax) {
    __shared__ float temp[8];
    int row = blockIdx.x;
    a += row*cols;
    float sum = 0.f;
    if (softmax) {
        float high = -CUDART_INF_F;
        for (int i=threadIdx.x; i<cols; i+=blockDim.x) high=fmaxf(high,a[i]);
        high = reduce<true>(high,temp);
        y += row*cols;
        for (int i=threadIdx.x; i<cols; i+=blockDim.x) {
            float e=expf(a[i]-high);
            y[i]=e;
            sum+=e;
        }
        sum = reduce<false>(sum,temp);
        for(int i=threadIdx.x; i<cols; i+=blockDim.x) y[i]/=sum;
    } else {
        for(int i=threadIdx.x; i<cols; i+=blockDim.x) sum += a[i];
        sum = reduce<false>(sum,temp);
        if(threadIdx.x==0) y[row]=sum/cols;
    }
}

__global__ void unfold(float* y, const float* x, int size, int width, int channels,
                       int kh, int kw, int oh, int ow, int height, int sh, int sw, int ph, int pw) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    int j=i/channels, c=i%channels;
    int kx=j%kw;
    j/=kw;
    int ky=j%kh;
    j/=kh;
    int ix=j%ow*sw+kx-pw, iy=j/ow*sh+ky-ph;
    y[i]=(unsigned(ix)<unsigned(width) && unsigned(iy)<unsigned(height))
        ? x[(iy*width+ix)*channels+c] : 0.f;
}

// The small v4 landmark backbone differs from the ordinary CUDA
// predictor in two FP32 accumulation orders. Respect the CPU delegate's
// column-major depthwise pass and initial bias to keep recurrent crops.
template<bool Columns>
__global__ void depthwise(float* y,const float* x,const float* w,const float* bias,Command q) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= q.size) return;
    const int* p=q.p;
    int width=p[0], channels=p[1], kh=p[2], kw=p[3], ow=p[5], height=p[6];
    int c=i%channels, j=i/channels;
    int ix=(j%ow)*p[8]-p[10], iy=(j/ow)*p[7]-p[9];
    float acc=bias ? bias[c] : 0.f;
    for(int outer=0;outer<(Columns?kw:kh);++outer) {
        for(int inner=0;inner<(Columns?kh:kw);++inner) {
            int dy=Columns?inner:outer, dx=Columns?outer:inner;
            if(unsigned(iy+dy)<unsigned(height) && unsigned(ix+dx)<unsigned(width))
                acc=fmaf(x[((iy+dy)*width+ix+dx)*channels+c],w[(dy*kw+dx)*channels+c],acc);
        }
    }
    y[i]=p[11] ? fmaxf(acc,0.f) : acc;
}

// Each block computes a 64x64 output tile using 256 threads and 16 FP32
// accumulators per thread. Coalesced global loads cover both attention layouts.
template<bool TA, bool TB, bool InitialBias=false>
__global__ void gemm(float* y,const float* a,const float* b,const float* bias,
                     int M,int N,int K,int stepA,int stepB,int relu) {
    __shared__ float lhs[16][65],rhs[16][65];
    int tx=threadIdx.x, ty=threadIdx.y;
    int row=blockIdx.y*64, col=blockIdx.x*64;
    int batch=blockIdx.z;
    a += batch*stepA; b += batch*stepB; y += batch*M*N;
    float r[4][4]={};
    if constexpr (InitialBias) {
        #pragma unroll
        for (int i=0;i<4;++i) {
            #pragma unroll
            for (int j=0;j<4;++j) {
                int n=col+tx+j*16;
                if(n<N) r[i][j]=bias[n];
            }
        }
    }
    for(int base=0;base<K;base+=16) {
        #pragma unroll
        for(int j=0;j<4;++j) {
            int am=TA ? tx+j*16 : ty+j*16;
            int ak=TA ? ty : tx;
            int bn=TB ? ty+j*16 : tx+j*16;
            int bk=TB ? tx : ty;
            int ai=TA ? (base+ak)*M+row+am : (row+am)*K+base+ak;
            int bi=TB ? (col+bn)*K+base+bk : (base+bk)*N+col+bn;
            lhs[ak][am]=(row+am<M && base+ak<K) ? a[ai] : 0.f;
            rhs[bk][bn]=(col+bn<N && base+bk<K) ? b[bi] : 0.f;
        }
        __syncthreads();
        #pragma unroll
        for(int k=0;k<16;++k) {
            #pragma unroll
            for(int i=0;i<4;++i) {
                float left=lhs[k][ty+i*16];
                #pragma unroll
                for(int j=0;j<4;++j)
                    r[i][j]=fmaf(left,rhs[k][tx+j*16],r[i][j]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for(int i=0;i<4;++i) {
        int m=row+ty+16*i;
        #pragma unroll
        for(int j=0;j<4;++j) {
            int n=col+tx+16*j;
            if(m<M && n<N) {
                float v=InitialBias?r[i][j]:r[i][j]+(bias ? bias[n] : 0.f);
                y[m*N+n]=relu ? fmaxf(v,0.f) : v;
            }
        }
    }
}

// An FP32 tile is loaded in 16-byte vectors, then transposed into shared
// memory. Pad the rows to keep neighbouring vectors on different banks.
template<int R, int L>
__device__ __forceinline__ void load_tile(float *v,const float* __restrict__ in,int i,int l,int K,int rows) {
    constexpr int step=L;
    #pragma unroll
    for (int j=0;j<R;j+=step) {
        float4 data=(j+i<rows)? *reinterpret_cast<const float4*>(in+(i+j)*K+l) : make_float4(0,0,0,0);
        int o=(j/step)*4;
        v[o]=data.x;v[o+1]=data.y;v[o+2]=data.z;v[o+3]=data.w;
    }
}
template<int R, int L, int S>
__device__ __forceinline__ void store_tile(const float *v,float* dst,int i,int l) {
    #pragma unroll
    for(int j=0;j<R;j+=L) {
        int o=j/L*4;
        #pragma unroll
        for(int e=0;e<4;++e) dst[(l+e)*S+i+j]=v[o+e];
    }
}
// A lane reads adjacent pairs along the row/column dimension. Other pairs
// belonging to it are separated by a full row of lanes. This reduces shared
// loads without reordering the K dimension of an FP32 dot product.
template<int L>
__device__ __forceinline__ int pair_index(int lane,int element) {
    return 2*lane+(element/2)*(2*L)+(element%2);
}
template<int Count,int L>
__device__ __forceinline__ void read_pairs(const float* src,float* out,int lane) {
    #pragma unroll
    for(int i=0;i<Count;i+=2) {
        float2 value=*reinterpret_cast<const float2*>(src+pair_index<L>(lane,i));
        out[i]=value.x; out[i+1]=value.y;
    }
}
// Dense v4 transformer layers compute A [M,K] times B [N,K] transposed.
// Prefetch the next K block while computing on the current one. No reduction
// across threads. Keep the exact scalar kernel's FMA order, bias and format.
template<int BM,int BN,int BK,int X,int Y>
__global__ void dense(float* __restrict__ y,const float* __restrict__ a,
                      const float* __restrict__ b,const float* __restrict__ bias,
                      int M,int N,int K) {
    constexpr int T=X*Y, RM=BM/Y, RN=BN/X;
    constexpr int S=BM+BN+2;
    static_assert(BM%(2*Y)==0 && BN%(2*X)==0 && 2*BK*S*sizeof(float)<=48*1024);
    __shared__ __align__(16) float buf[2*BK*S];
    const int tid=threadIdx.x, tx=tid%X, ty=tid/X;
    const int row=blockIdx.y*BM,col=blockIdx.x*BN;
    const int ik=(tid%(BK/4))*4, lane=tid/(BK/4);
    constexpr int step=T*4/BK;
    static_assert(BM%step==0 && BN%step==0);
    float r[RM][RN]={},la[BM*BK/T],lb[BN*BK/T];
    a+=row*K;b+=col*K;
    load_tile<BM,step>(la,a,lane,ik,K,M-row);
    load_tile<BN,step>(lb,b,lane,ik,K,BN);
    store_tile<BM,step,S>(la,buf,lane,ik);
    store_tile<BN,step,S>(lb,buf+BM,lane,ik);
    __syncthreads();
    int idx=0;
    #pragma unroll 1
    for(int base=BK;base<=K;base+=BK) {
        if (base<K) {
            load_tile<BM,step>(la,a+base,lane,ik,K,M-row);
            load_tile<BN,step>(lb,b+base,lane,ik,K,BN);
        }
        #pragma unroll
        for(int k=0;k<BK;++k) {
            float lv[RM],rv[RN];
            read_pairs<RM,Y>(buf+idx+k*S,lv,ty);
            read_pairs<RN,X>(buf+idx+k*S+BM,rv,tx);
            #pragma unroll
            for(int i=0;i<RM;++i) {
                #pragma unroll
                for(int j=0;j<RN;++j)
                    r[i][j]=fmaf(lv[i],rv[j],r[i][j]);
            }
        }
        idx=BK*S-idx;
        store_tile<BM,step,S>(la,buf+idx,lane,ik);
        store_tile<BN,step,S>(lb,buf+idx+BM,lane,ik);
        __syncthreads();
    }
    #pragma unroll
    for(int i=0;i<RM;++i) {
        int m=row+pair_index<Y>(ty,i);
        if(m<M){
            #pragma unroll
            for(int j=0;j<RN;++j) {
                int n=col+pair_index<X>(tx,j);
                y[m*N+n]=r[i][j]+bias[n];
            }
        }
    }
}

cudaError_t emit(Context* ctx,const Command& q) {
    auto stream=ctx->stream;
    float* y=ctx->base+q.out;
    float* a=ctx->base+q.a;
    float* b=q.b<0 ? nullptr : ctx->base+q.b;
    float* c=q.c<0 ? nullptr : ctx->base+q.c;
    const int* p=q.p;
    int blocks=(q.size+255)/256;
    if(q.op<22) pointwise<<<blocks,256,0,stream>>>(y,a,b,c,q);
    else if(q.op==22) move4<<<blocks,256,0,stream>>>(y,a,q);
    else if(q.op==23) row_reduce<<<p[0],256,0,stream>>>(y,a,p[1],p[2]);
    else if(q.op==24) unfold<<<blocks,256,0,stream>>>(y,a,q.size,p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7],p[8],p[9],p[10]);
    else if(q.op==25) depthwise<false><<<blocks,256,0,stream>>>(y,a,b,c,q);
    else if(q.op==28) depthwise<true><<<blocks,256,0,stream>>>(y,a,b,c,q);
    else if(q.op==27) {
        if(!c || p[6] || !p[7] || p[3]!=1) return cudaErrorInvalidValue;
        dim3 grid((p[1]+63)/64,(p[0]+63)/64),threads(16,16);
        gemm<false,true,true><<<grid,threads,0,stream>>>(y,a,b,c,p[0],p[1],p[2],0,0,p[8]);
    }
    else if(q.op==26) {
        // Static unbatched projections with verified alignment and no fused
        // activation. Other ranks, strides and attention use the generic GEMM.
        if (!p[6] && p[7] && p[3]==1 && c && !p[8] && p[1]%64==0 && p[2]%32==0
                && ((q.a|q.b)&3)==0 && p[1]>=1024 && p[2]>=1024) {
            const int m=p[0], n=p[1], k=p[2];
            #define DENSE(M,N,K,X,Y) dense<M,N,K,X,Y><<<dim3(n/N,(m+M-1)/M),X*Y,0,stream>>>(y,a,b,c,m,n,k)
            if (m<=16) {
                if (n>=4096) DENSE(16,32,32,8,8); else DENSE(16,16,32,8,8);
            } else if (m>=768) {
                if (n%128==0 && k>=4096) DENSE(128,128,16,16,16);
                else if (n%128==0 && n>=4096) DENSE(64,128,16,16,8);
                else DENSE(64,64,16,8,8);
            } else if (n>=4096) {
                DENSE(48,64,16,8,8);
            } else if (k>=4096) {
                DENSE(96,64,32,8,16);
            } else {
                DENSE(48,32,16,8,8);
            }
            #undef DENSE
            return cudaPeekAtLastError();
        }
        dim3 grid((p[1]+63)/64,(p[0]+63)/64,p[3]),threads(16,16);
        #define MUL(A,B) gemm<A,B><<<grid,threads,0,stream>>>(y,a,b,c,p[0],p[1],p[2],p[4],p[5],p[8])
        if(p[6]) {
            if(p[7]) MUL(true,true); else MUL(true,false);
        } else {
            if(p[7]) MUL(false,true); else MUL(false,false);
        }
        #undef MUL
    } else return cudaErrorInvalidValue;
    return cudaPeekAtLastError();
}

#ifdef GNM_FUSED_GMR
#include "exact_ops.cuh"
#endif

cudaError_t capture(Context* ctx,int slot,const Command* commands,int count) {
    cudaGraph_t graph=nullptr;
    cudaError_t status=cudaStreamBeginCapture(ctx->stream,cudaStreamCaptureModeThreadLocal);
    if(status!=cudaSuccess) return status;
    for(int i=0;i<count && status==cudaSuccess;++i){
#ifdef GNM_FUSED_GMR
        if(emit_optimized(ctx,commands,count,i,3)){
            status=cudaPeekAtLastError();
            continue;
        }
#endif
        status=emit(ctx,commands[i]);
    }
    auto end=cudaStreamEndCapture(ctx->stream,&graph);
    if(status==cudaSuccess) status=end;
    if(status==cudaSuccess) status=cudaGraphInstantiate(&ctx->executable[slot],graph,0);
    if(graph) cudaGraphDestroy(graph);
    return status;
}
}

#define CHECK(x) do { cudaError_t code=(x); if(code!=cudaSuccess) return int(code); } while(0)
GNM const char* gnm_error(int code) { return cudaGetErrorString(cudaError_t(code)); }
GNM int gnm_create_v2(Context** output, size_t capacity, const void* model, size_t bytes,
                      const Transfer* layout,int segments,const Command* commands,int count) {
    // Validate the complete partition before CUDA allocation. Adjacent
    // segments may have a small gap only on the device side.
    if(!output || !model || !layout || segments<1 || !commands || count<1)
        return int(cudaErrorInvalidValue);
    size_t src=0,dst=0;
    for(int i=0;i<segments;++i) {
        const auto& part=layout[i];
        if(part.source!=src || part.target<dst || part.target>capacity ||
           part.bytes==0 || part.bytes>bytes-src || part.bytes>capacity-part.target)
            return int(cudaErrorInvalidValue);
        src+=part.bytes;
        dst=part.target+part.bytes;
    }
    if(src!=bytes) return int(cudaErrorInvalidValue);
    auto ctx=new(std::nothrow) Context;
    if(!ctx) return int(cudaErrorMemoryAllocation);
    *output=ctx;
    CHECK(cudaGetDevice(&ctx->device));
    CHECK(cudaStreamCreateWithFlags(&ctx->stream,cudaStreamNonBlocking));
    CHECK(cudaMalloc(&ctx->base,capacity));
    for(int i=0;i<segments;++i) {
        const auto& part=layout[i];
        auto* to=reinterpret_cast<unsigned char*>(ctx->base)+part.target;
        auto* from=static_cast<const unsigned char*>(model)+part.source;
        CHECK(cudaMemcpyAsync(to,from,part.bytes,cudaMemcpyHostToDevice,ctx->stream));
    }
    CHECK(cudaStreamSynchronize(ctx->stream));
    ctx->capacity=capacity;
    CHECK(capture(ctx,0,commands,count));
    return 0;
}

GNM int gnm_select(Context* ctx,int slot,size_t capacity,const Command* commands,int count) {
    if(!ctx || slot<0 || slot>=2 || capacity>ctx->capacity || !commands || count<1)
        return int(cudaErrorInvalidValue);
    int device;
    CHECK(cudaGetDevice(&device));
    if(device!=ctx->device) return int(cudaErrorInvalidDevice);
    if(!ctx->executable[slot]) CHECK(capture(ctx,slot,commands,count));
    ctx->slot=slot;
    return 0;
}

GNM int gnm_run(Context* ctx,int count,int input_count,const int* offsets,
                const int* sizes,void** data) {
    int device;
    CHECK(cudaGetDevice(&device));
    if(device!=ctx->device) return int(cudaErrorInvalidDevice);
    for(int i=0;i<input_count;++i)
        CHECK(cudaMemcpyAsync(ctx->base+offsets[i],data[i],sizes[i],cudaMemcpyHostToDevice,ctx->stream));
    CHECK(cudaGraphLaunch(ctx->executable[ctx->slot],ctx->stream));
    for(int i=input_count;i<count;++i)
        CHECK(cudaMemcpyAsync(data[i],ctx->base+offsets[i],sizes[i],cudaMemcpyDeviceToHost,ctx->stream));
    CHECK(cudaStreamSynchronize(ctx->stream));
    return 0;
}

GNM void gnm_destroy(Context* ctx) {
    if(!ctx) return;
    int prior=-1;
    cudaGetDevice(&prior);
    if(prior!=ctx->device && ctx->device>=0) cudaSetDevice(ctx->device);
    if(ctx->stream) cudaStreamSynchronize(ctx->stream);
    for(auto graph:ctx->executable) if(graph) cudaGraphExecDestroy(graph);
    if(ctx->base) cudaFree(ctx->base);
    if(ctx->stream) cudaStreamDestroy(ctx->stream);
    if(prior!=ctx->device && prior>=0) cudaSetDevice(prior);
    delete ctx;
}
