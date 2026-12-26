
// Native FP32 improvements for the pinned v4 GMR command plans.
//
// Each leaf operation observes the same FP32 rounding boundary as the original
// separate kernels. In particular, E(x²)-E(x)², scale and residual additions
// MUST NOT contract to FMA. The two reduce calls use the unchanged 256-thread
// warp and inter-warp reduction order. The 327-row branch shares intermediates
// with later heads; only the 326- and 9-row normalizations permit this fusion.
__global__ void normalize_1024(float* __restrict__ y,const float* __restrict__ x,
                               const float* eps,const float* gain,const float* bias){
    __shared__ float scratch[8];
    const int lane=threadIdx.x;
    const int id=blockIdx.x*1024+lane;
    float values[4],sum=0.f,square=0.f;
    #pragma unroll
    for(int i=0;i<4;++i){
        float value=x[id+i*256];
        values[i]=value;
        sum=__fadd_rn(sum,value);
        square=__fadd_rn(square,__fmul_rn(value,value));
    }
    float mean=__fdiv_rn(reduce<false>(sum,scratch),1024.f);
    float ms=__fdiv_rn(reduce<false>(square,scratch),1024.f);
    float variance=fmaxf(__fsub_rn(ms,__fmul_rn(mean,mean)),0.f);
    float inv=rsqrtf(__fadd_rn(variance,eps[0]));
    #pragma unroll
    for(int i=0;i<4;++i){
        const int col=lane+i*256;
        float centered=__fsub_rn(values[i],mean);
        float scaled=__fmul_rn(inv,gain[col]);
        y[id+i*256]=__fadd_rn(__fmul_rn(centered,scaled),bias[col]);
    }
}

static bool recognized_norm(const Command* c) {
    const int rows=c[1].size, size=rows*1024;
    if((rows!=326&&rows!=9)||c[0].size!=size||c[0].a!=c[0].b||c[0].a==c[10].out)return false;
    auto point=[&](int i,int op,int length,int left=0,int right=0,int act=0){
        return c[i].op==op && c[i].size==length && c[i].p[0]==act &&
               c[i].p[1]==left && c[i].p[2]==right;
    };
    auto mean=[&](int i,int source){
        return c[i].op==23 && c[i].size==rows && c[i].a==source &&
               c[i].p[0]==rows && c[i].p[1]==1024 && c[i].p[2]==0;
    };
    return point(0,3,size) && mean(1,c[0].a) && mean(2,c[0].out)
        && point(3,3,rows) && c[3].a==c[1].out && c[3].b==c[1].out
        && point(4,2,rows,0,0,1) && c[4].a==c[2].out && c[4].b==c[3].out
        && point(5,2,size,0,-1024) && c[5].a==c[0].a && c[5].b==c[1].out
        && point(6,1,rows,0,1) && c[6].a==c[4].out && c[6].b>=0
        && point(7,14,rows) && c[7].a==c[6].out
        && point(8,3,size,-1024,1024) && c[8].a==c[7].out && c[8].b>=0
        && point(9,3,size) && c[9].a==c[5].out && c[9].b==c[8].out
        && point(10,1,size,0,1024) && c[10].a==c[9].out && c[10].b>=0;
}

// Exact moves: transpose tokens and channels, or reorder contiguous groups
// of 64 floats. Shared tile padding avoids bank conflicts on column reads.
__global__ void transpose_tokens(float* __restrict__ y,const float* __restrict__ x,
                                 int rows,int cols){
    __shared__ float tile[32][33];
    const int tx=threadIdx.x,ty=threadIdx.y;
    const int col=blockIdx.x*32,row=blockIdx.y*32;
    #pragma unroll
    for(int i=0;i<32;i+=8)
        if(row+ty+i<rows && col+tx<cols)tile[ty+i][tx]=x[(row+ty+i)*cols+col+tx];
    __syncthreads();
    #pragma unroll
    for(int i=0;i<32;i+=8)
        if(col+ty+i<cols && row+tx<rows)y[(col+ty+i)*rows+row+tx]=tile[tx][ty+i];
}
__global__ void split_heads(float4* __restrict__ y,const float4* __restrict__ x,int rows){
    int r=blockIdx.x*8+threadIdx.y,h=blockIdx.y;
    if(r<rows)y[(h*rows+r)*16+threadIdx.x]=x[(r*16+h)*16+threadIdx.x];
}
static bool emit_head_move(Context* ctx,const Command& q) {
    const int* p=q.p;
    if(p[0]!=1||p[12]!=1||p[13]!=0||p[4]!=q.size||q.a==q.out)return false;
    const int s=q.size/1024;
    if((s!=9&&s!=326&&s!=327)||s*1024!=q.size)return false;
    auto src=ctx->base+q.a;
    auto dst=ctx->base+q.out;
    int rows,cols;
    if(p[1]==16&&p[2]==64&&p[3]==s&&p[5]==64&&p[6]==1&&p[7]==1024){
        rows=s;cols=1024;
    } else if(p[1]==s&&p[2]==16&&p[3]==64&&p[5]==1&&p[6]==64*s&&p[7]==s){
        rows=1024;cols=s;
    } else if(p[1]==16&&p[2]==s&&p[3]==64&&p[5]==64&&p[6]==1024&&p[7]==1&&((q.a|q.out)&3)==0){
        split_heads<<<dim3((s+7)/8,16),dim3(16,8),0,ctx->stream>>>(
            reinterpret_cast<float4*>(dst),reinterpret_cast<const float4*>(src),s);
        return true;
    } else return false;
    transpose_tokens<<<dim3((cols+31)/32,(rows+31)/32),dim3(32,8),0,ctx->stream>>>(dst,src,rows,cols);
    return true;
}

// During graph capture, consume either exactly one recognized subgraph or
// nothing. Non-GMR graphs and unrecognized shapes use the original dispatcher.
static bool emit_optimized(Context* ctx,const Command* commands,int count,int& i,int flags){
    if(count!=1706&&count!=1654)return false;
    const auto* c=commands+i;
    if((flags&1)&&c[0].op==3&&count-i>=11&&recognized_norm(c)){
        auto x=ctx->base;
        normalize_1024<<<c[1].size,256,0,ctx->stream>>>(x+c[10].out,x+c[0].a,x+c[6].b,x+c[8].b,x+c[10].b);
        i+=10;
        return true;
    }
    return (flags&2) && c[0].op==22 && emit_head_move(ctx,*c);
}
