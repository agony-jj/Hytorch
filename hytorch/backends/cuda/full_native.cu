// FP32 first-order primitives.
template<class Index>
__global__ void cross_entropy_rows(const float* x,const Index* target,float* loss,float* slope,int classes) {
    __shared__ float values[256];
    int row=blockIdx.x;
    const float* logits=x+(int64_t)row*classes;
    float peak=-INFINITY;
    for (int c=threadIdx.x;c<classes;c+=256) peak=fmaxf(peak,logits[c]);
    values[threadIdx.x]=peak;
    __syncthreads();
    for (int gap=128;gap;gap/=2) {
        if (threadIdx.x<gap) values[threadIdx.x]=fmaxf(values[threadIdx.x],values[threadIdx.x+gap]);
        __syncthreads();
    }
    peak=values[0];
    __syncthreads();
    float sum=0.f;
    for (int c=threadIdx.x;c<classes;c+=256) sum+=expf(logits[c]-peak);
    sum=block_sum(sum,values);
    int label=(int)(target[row]%classes);
    if (label<0) label+=classes;
    if (threadIdx.x==0) loss[row]=(peak-logits[label])+logf(sum);
    for (int c=threadIdx.x;c<classes;c+=256)
        slope[(int64_t)row*classes+c]=expf(logits[c]-peak)/sum-(c==label);
}

API int hy_cross_entropy(const float* x,const void* labels,float* rows,float* slope,
                         int n,int classes,int wide,void* stream) {
    if (wide) cross_entropy_rows<<<n,256,0,(cudaStream_t)stream>>>(x,(const int64_t*)labels,rows,slope,classes);
    else cross_entropy_rows<<<n,256,0,(cudaStream_t)stream>>>(x,(const int*)labels,rows,slope,classes);
    return (int)cudaGetLastError();
}
#include <stddef.h>
struct HyTensorMeta {
    int64_t size, shape[8], a_stride[8], b_stride[8];
    int32_t ndim, split, op, reserved;
    float scalar;
    int32_t padding;
};
static_assert(sizeof(HyTensorMeta)==224, "HyTensorMeta ABI");
static_assert(offsetof(HyTensorMeta, scalar)==216, "HyTensorMeta scalar ABI");
__device__ int64_t hy_offset(int64_t i, const int64_t* shape,
                            const int64_t* strides, int begin, int end) {
    int64_t offset=0;
    for(int d=end-1;d>=begin;--d) {offset+=(i%shape[d])*strides[d];i/=shape[d];}
    return offset;
}
__device__ float hy_ftz(float x) {
    unsigned bits=__float_as_uint(x);
    return (bits & 0x7f800000u)==0 ? __uint_as_float(bits & 0x80000000u) : x;
}
__global__ void hy_elementwise_kernel(const float* a,const float* b,float* y,HyTensorMeta p) {
    for(int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;i<p.size;i+=(int64_t)gridDim.x*blockDim.x) {
        float x=a?a[hy_offset(i,p.shape,p.a_stride,0,p.ndim)]:0.f;
        float z=b?b[hy_offset(i,p.shape,p.b_stride,0,p.ndim)]:p.scalar;
        if(p.op!=0 && p.op!=9) {x=hy_ftz(x);z=hy_ftz(z);}
        float v;
        switch(p.op) {
        case 0:v=x;break; // pack
        case 1:v=__fadd_rn(x,z);break;
        case 2:v=__fsub_rn(x,z);break;
        case 3:v=__fmul_rn(x,z);break;
        case 4:v=__fdiv_rn(x,z);break;
        case 5:v=-x;break;
        case 6:v=powf(x,z);break;
        case 7:v=(isnan(x)||x>0.f)?x:0.f;break;
        case 8:v=tanhf(x);break;
        case 9:v=p.scalar;break;
        case 10:v=__fmul_rn(x>0.f?1.f:0.f,z);break;
        case 11:v=__fmul_rn(z,__fsub_rn(1.f,__fmul_rn(x,x)));break;
        case 12:v=expf(x);break;
        case 13:v=logf(x);break;
        case 14:v=sinf(x);break;
        case 15:v=cosf(x);break;
        default:v=nanf("");
        }
        y[i]=(p.op==0||p.op==9)?v:hy_ftz(v);
    }
}
static bool hy_meta_ok(const HyTensorMeta* p) {
    if(!p || p->ndim<0 || p->ndim>8 || p->size<0)return false;
    int64_t size=1;
    for(int d=0;d<p->ndim;++d) {
        if(p->shape[d]<0 || (p->shape[d] && size>INT64_MAX/p->shape[d]))return false;
        size*=p->shape[d];
    }
    return size==p->size;
}
API int hy_elementwise(const float* a,const float* b,float* y,const HyTensorMeta* p,void* stream) {
    if(!hy_meta_ok(p)||!y||p->op<0||p->op>15||(p->op!=9&&!a))return (int)cudaErrorInvalidValue;
    if(p->size)hy_elementwise_kernel<<<(unsigned)std::min<int64_t>((p->size+255)/256,65535),256,0,(cudaStream_t)stream>>>(a,b,y,*p);
    return (int)cudaGetLastError();
}
// One block per output. Fixed tree, explicit FP32 add, no global atomics.
__global__ void hy_reduce_kernel(const float* x,float* y,HyTensorMeta p,int64_t outer,int64_t inner) {
    __shared__ float values[256];
    for(int64_t row=blockIdx.x;row<outer;row+=gridDim.x) {
        int64_t base=hy_offset(row,p.shape,p.a_stride,0,p.split);
        float sum=0.f;
        for(int64_t k=threadIdx.x;k<inner;k+=256)
            sum=__fadd_rn(sum,x[base+hy_offset(k,p.shape,p.a_stride,p.split,p.ndim)]);
        values[threadIdx.x]=sum;__syncthreads();
        for(int s=128;s>0;s>>=1) {
            if(threadIdx.x<s)values[threadIdx.x]=__fadd_rn(values[threadIdx.x],values[threadIdx.x+s]);
            __syncthreads();
        }
        if(threadIdx.x==0)y[row]=values[0];
        __syncthreads();
    }
}
API int hy_reduce(const float* x,float* y,const HyTensorMeta* p,void* stream) {
    if(!hy_meta_ok(p)||!y||!x||p->split<0||p->split>p->ndim)return (int)cudaErrorInvalidValue;
    int64_t outer=1,inner=1;
    for(int d=0;d<p->split;++d)outer*=p->shape[d];
    for(int d=p->split;d<p->ndim;++d)inner*=p->shape[d];
    if(outer)hy_reduce_kernel<<<(unsigned)std::min<int64_t>(outer,65535),256,0,(cudaStream_t)stream>>>(x,y,*p,outer,inner);
    return (int)cudaGetLastError();
}
// CuPy legacy SGD uses separate multiply and subtract compiled with FTZ.
// Local PTX FTZ affects this operator only; no global fast-math or contraction.
__global__ void hy_sgd_tensor_kernel(float* p,const float* g,HyTensorMeta m,float lr) {
    for(int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;i<m.size;i+=(int64_t)gridDim.x*blockDim.x) {
        int64_t pi=hy_offset(i,m.shape,m.a_stride,0,m.ndim);
        float grad=g[hy_offset(i,m.shape,m.b_stride,0,m.ndim)],delta,result;
        asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(delta):"f"(lr),"f"(grad));
        asm("sub.rn.ftz.f32 %0, %1, %2;" : "=f"(result):"f"(p[pi]),"f"(delta));
        p[pi]=result;
    }
}
API int hy_sgd_tensor(float* p,const float* g,const HyTensorMeta* m,float lr,void* stream) {
    if(!hy_meta_ok(m)||!p||!g)return (int)cudaErrorInvalidValue;
    if(m->size)hy_sgd_tensor_kernel<<<(unsigned)std::min<int64_t>((m->size+255)/256,65535),256,0,(cudaStream_t)stream>>>(p,g,*m,lr);
    return (int)cudaGetLastError();
}
__global__ void hy_pool_backward_kernel(const float* gy,const int64_t* indexes,float* gx,
    int64_t N,int64_t C,int64_t H,int64_t W,int64_t KH,int64_t KW,
    int64_t SH,int64_t SW,int64_t PH,int64_t PW,int64_t OH,int64_t OW) {
    for(int64_t i=(int64_t)blockIdx.x*256+threadIdx.x;i<N*C*H*W;i+=(int64_t)gridDim.x*256) {
        int64_t x=i%W,y=i/W%H,nc=i/(H*W),yp=y+PH,xp=x+PW;
        int64_t kh0=max((int64_t)0,yp-(OH-1)*SH),kh1=min(KH-1,yp);
        int64_t kw0=max((int64_t)0,xp-(OW-1)*SW),kw1=min(KW-1,xp);
        kh0+=(yp-kh0)%SH;kw0+=(xp-kw0)%SW;
        float sum=0.f;
        for(int64_t kh=kh0;kh<=kh1;kh+=SH)for(int64_t kw=kw0;kw<=kw1;kw+=SW) {
            int64_t q=(nc*OH+(yp-kh)/SH)*OW+(xp-kw)/SW;
            if(indexes[q]==kh*KW+kw)sum=__fadd_rn(sum,gy[q]);
        }
        gx[i]=sum;
    }
}
API int hy_pool_backward(const float* gy,const int64_t* indexes,float* gx,
    int N,int C,int H,int W,int KH,int KW,int SH,int SW,int PH,int PW,int OH,int OW,void* stream) {
    if(!gy||!indexes||!gx||N<=0||C<=0||H<=0||W<=0||KH<=0||KW<=0||SH<=0||SW<=0||PH<0||PW<0||OH<=0||OW<=0)return (int)cudaErrorInvalidValue;
    hy_pool_backward_kernel<<<(unsigned)std::min<int64_t>(((int64_t)N*C*H*W+255)/256,65535),256,0,(cudaStream_t)stream>>>(gy,indexes,gx,N,C,H,W,KH,KW,SH,SW,PH,PW,OH,OW);
    return (int)cudaGetLastError();
}
