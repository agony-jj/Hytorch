// NCHW and NC share the same channel reduction (spatial=1 for NC).

template<bool Backward>
__global__ void bn_reduce(const float* x,const float* gy,float* mean,float* inv,
                          float* running_mean,float* running_var,float* dg,float* db,
                          int n,int channels,int spatial,float decay,float eps) {
    __shared__ float buf[256];
    int ch=blockIdx.x, count=n*spatial;
    float a=0.f,b=0.f;
    for (int j=threadIdx.x;j<count;j+=blockDim.x) {
        int i=(j/spatial*channels+ch)*spatial+j%spatial;
        if (Backward) {
            a+=gy[i];
            b+=gy[i]*((x[i]-mean[ch])*inv[ch]);
        } else a+=x[i];
    }
    a=block_sum(a,buf);
    if (Backward) {
        b=block_sum(b,buf);
        if (threadIdx.x==0) {db[ch]=a;dg[ch]=b;}
    } else {
        float m=a/count;
        for (int j=threadIdx.x;j<count;j+=blockDim.x) {
            int i=(j/spatial*channels+ch)*spatial+j%spatial;
            float centered=x[i]-m;
            b+=centered*centered;
        }
        float var=block_sum(b,buf)/count;
        if (threadIdx.x==0) {
            mean[ch]=m;inv[ch]=1.f/sqrtf(var+eps);
            running_mean[ch]=decay*running_mean[ch]+(1.f-decay)*m;
            running_var[ch]=decay*running_var[ch]+(1.f-decay)*((float)count/max(1,count-1))*var;
        }
    }
}

template<bool Backward>
__global__ void bn_apply(const float* x,const float* gamma,const float* beta,const float* gy,
                         const float* mean,const float* scale,const float* dg,const float* db,
                         float* out,int size,int channels,int spatial,bool use_var,float eps) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=size) return;
    int ch=(i/spatial)%channels;
    float inv=use_var?1.f/sqrtf(scale[ch]+eps):scale[ch];
    float xc=(x[i]-mean[ch])*inv;
    if (Backward) {
        float count=(float)(size/channels);
        out[i]=(gy[i]-db[ch]/count-xc*dg[ch]/count)*(gamma[ch]*inv);
    } else out[i]=gamma[ch]*xc+beta[ch];
}

API int hy_batchnorm(const float* x,const float* gamma,const float* beta,float* running_mean,
        float* running_var,float* mean,float* inv,float* out,int n,int c,int s,float decay,float eps,
        int train,void* stream) {
    if (train) {
        bn_reduce<false><<<c,256,0,(cudaStream_t)stream>>>(x,nullptr,mean,inv,running_mean,running_var,
                                                         nullptr,nullptr,n,c,s,decay,eps);
        cudaError_t status=cudaGetLastError();
        if (status!=cudaSuccess) return (int)status;
    }
    int size=n*c*s;
    bn_apply<false><<<(size+255LL)/256,256,0,(cudaStream_t)stream>>>(x,gamma,beta,nullptr,
        train?mean:running_mean,train?inv:running_var,nullptr,nullptr,out,size,c,s,!train,eps);
    return (int)cudaGetLastError();
}

API int hy_batchnorm_backward(const float* x,const float* gamma,const float* gy,float* mean,float* inv,
        float* gx,float* dg,float* db,int n,int c,int s,void* stream) {
    bn_reduce<true><<<c,256,0,(cudaStream_t)stream>>>(x,gy,mean,inv,nullptr,nullptr,dg,db,n,c,s,0.f,0.f);
    cudaError_t status=cudaGetLastError();
    if (status!=cudaSuccess) return (int)status;
    int size=n*c*s;
    bn_apply<true><<<(size+255LL)/256,256,0,(cudaStream_t)stream>>>(x,gamma,nullptr,gy,mean,inv,
                                                               dg,db,gx,size,c,s,false,0.f);
    return (int)cudaGetLastError();
}
