// A lane computes two scanlines across several filters, reusing input pixels.
// The original RGB tile remains a compile-time instantiation of the same kernel.
template<bool RGB5>
__global__ void conv_few_channels(const float* x,const float* weights,const float* bias,float* out,
                                  int c,int h,int w,int oc,int kh,int kw,int sh,int sw,
                                  int ph,int pw,int oh,int ow) {
    constexpr int filters=RGB5?6:4;
    if (RGB5) {c=3;oc=24;kh=kw=5;sh=sw=2;ph=pw=0;}
    int tiles=(ow+31)/32;
    int col=(RGB5?blockIdx.x:blockIdx.x%tiles)*32+threadIdx.x;
    int row=(RGB5?blockIdx.y:blockIdx.x/tiles)*2;
    int first=(RGB5?0:blockIdx.y*4*filters)+threadIdx.y;
    if (col>=ow || first>=oc) return;
    float sums[2][filters]={};
    #pragma unroll
    for (int ic=0;ic<c;++ic) {
        #pragma unroll
        for (int ky=0;ky<kh;++ky) {
            int y=row*sh+ky-ph;
            #pragma unroll
            for (int kx=0;kx<kw;++kx) {
                int ix=col*sw+kx-pw;
                if (!RGB5 && (unsigned)ix>=(unsigned)w) continue;
                int64_t base=((int64_t)blockIdx.z*c+ic)*h*w+ix;
                float a=(RGB5 || (unsigned)y<(unsigned)h)?x[base+(int64_t)y*w]:0.f;
                float b=(row+1<oh && (RGB5 || (unsigned)(y+sh)<(unsigned)h))?x[base+(int64_t)(y+sh)*w]:0.f;
                #pragma unroll
                for (int j=0;j<filters;++j) {
                    int f=first+4*j;
                    if (RGB5 || f<oc) {
                        float v=weights[((f*c+ic)*kh+ky)*kw+kx];
                        sums[0][j]=fmaf(a,v,sums[0][j]);
                        sums[1][j]=fmaf(b,v,sums[1][j]);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int j=0;j<filters;++j) {
        int f=first+4*j;
        if (RGB5 || f<oc) {
            int dst=((blockIdx.z*oc+f)*oh+row)*ow+col;
            float v=bias?bias[f]:0.f;
            out[dst]=sums[0][j]+v;
            if (row+1<oh) out[dst+ow]=sums[1][j]+v;
        }
    }
}

API int hy_rgb5s2(const float* x,const float* weights,const float* bias,float* out,
                  int n,int h,int w,int oh,int ow,void* stream) {
    dim3 grid((ow+31)/32,(oh+1)/2,n);
    conv_few_channels<true><<<grid,dim3(32,4),0,(cudaStream_t)stream>>>(x,weights,bias,out,3,h,w,24,5,5,2,2,0,0,oh,ow);
    return (int)cudaGetLastError();
}

API int hy_conv_few_channels(const float* x,const float* weights,const float* bias,float* out,
        int n,int c,int h,int w,int oc,int kh,int kw,int sh,int sw,int ph,int pw,int oh,int ow,void* stream) {
    dim3 grid(((ow+31LL)/32)*((oh+1LL)/2),(oc+15)/16,n);
    conv_few_channels<false><<<grid,dim3(32,4),0,(cudaStream_t)stream>>>(x,weights,bias,out,c,h,w,oc,kh,kw,sh,sw,ph,pw,oh,ow);
    return (int)cudaGetLastError();
}

// Gather the activation gradient from the packed (C,KH,KW,N,OH,OW) layout.
// Incrementing both taps by stride preserves the generic reduction order.
template<int K, int S>
__global__ void col2im_train(const float* columns, float* image,
                             int n, int c, int h, int w, int oh, int ow) {
    unsigned int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n*c*h*w) return;
    int x=i%w, y=(i/w)%h, channel=(i/(w*h))%c, sample=i/(w*h*c);
    float v=0.f;
    #pragma unroll
    for (int j=0; j<K; j+=S) {
        int ky=y%S+j, sy=(y-ky)/S;
        if (ky<K && y>=ky && sy<oh) {
            #pragma unroll
            for (int k=0; k<K; k+=S) {
                int kx=x%S+k, sx=(x-kx)/S;
                if (kx<K && x>=kx && sx<ow) {
                    int tap=(channel*K+ky)*K+kx;
                    v+=columns[((tap*n+sample)*oh+sy)*ow+sx];
                }
            }
        }
    }
    image[i]=v;
}
// One thread gathers four stride parities. Adjacent lanes read adjacent columns.
__global__ void col2im5s2_strip(const float* columns, float* image,
                                int n, int c, int h, int w, int oh, int ow) {
    int q=blockIdx.x*32+threadIdx.x, r=blockIdx.y*4+threadIdx.y;
    if (2*q>=w || 2*r>=h) return;
    int nc=blockIdx.z, sample=nc/c, channel=nc%c;
    float sums[2][2]={};
    #pragma unroll
    for (int j=0; j<3; ++j) {
        int sy=r-j;
        if ((unsigned)sy>=(unsigned)oh) continue;
        #pragma unroll
        for (int k=0; k<3; ++k) {
            int sx=q-k;
            if ((unsigned)sx>=(unsigned)ow) continue;
            #pragma unroll
            for (int dy=0; dy<2; ++dy)
                #pragma unroll
                for (int dx=0; dx<2; ++dx) {
                    int ky=2*j+dy, kx=2*k+dx;
                    if (ky<5 && kx<5) {
                        int tap=(channel*5+ky)*5+kx;
                        sums[dy][dx]+=columns[((tap*n+sample)*oh+sy)*ow+sx];
                    }
                }
        }
    }
    #pragma unroll
    for (int dy=0; dy<2; ++dy)
        #pragma unroll
        for (int dx=0; dx<2; ++dx)
            if (2*r+dy<h && 2*q+dx<w)
                image[(nc*h+2*r+dy)*w+2*q+dx]=sums[dy][dx];
}

API int hy_col2im_train(const float* col, float* img, int n, int c, int h, int w,
                        int k, int oh, int ow, void* stream) {
    unsigned int blocks=((unsigned int)(n*c*h*w)+255)/256;
    if (k==5 && n*c<=65535 && (h+7)/8<=65535) {
        dim3 grid((w+63)/64,(h+7)/8,n*c);
        col2im5s2_strip<<<grid,dim3(32,4),0,(cudaStream_t)stream>>>(col,img,n,c,h,w,oh,ow);
    } else if (k==5)
        col2im_train<5,2><<<blocks,256,0,(cudaStream_t)stream>>>(col,img,n,c,h,w,oh,ow);
    else
        col2im_train<3,1><<<blocks,256,0,(cudaStream_t)stream>>>(col,img,n,c,h,w,oh,ow);
    return (int)cudaGetLastError();
}

__global__ void gemm_splitk_reduce(const float* partial, float* out, int size, int slices) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=size) return;
    float sum=0;
    for (int s=0; s<slices; ++s) sum+=partial[(int64_t)s*size+i];
    out[i]=sum;
}

// Each block owns one K partition and computes all 24 x 75 RGB weight gradients.
__global__ void rgb_dweight_partials(const float* a, const float* b, float* partial, int k) {
    constexpr int tile=16;
    __shared__ float left[tile][25], right[tile][80];
    int tid=threadIdx.x, row=tid/16, col=tid%16;
    int tiles=(k+tile-1)/tile;
    int begin=tile*((int64_t)tiles*blockIdx.x/gridDim.x);
    int end=min(k, (int)(tile*((int64_t)tiles*(blockIdx.x+1)/gridDim.x)));
    float accum[3][5]={};
    for (int base=begin; base<end; base+=tile) {
        for (int i=tid; i<24*tile; i+=128) {
            int r=i/tile, q=i%tile;
            left[q][r]=base+q<k ? a[(int64_t)r*k+base+q] : 0;
        }
        for (int i=tid; i<tile*80; i+=128) {
            int q=i/80, c=i%80;
            right[q][c]=(c<75 && base+q<k) ? b[(int64_t)(base+q)*75+c] : 0;
        }
        __syncthreads();
        #pragma unroll
        for (int q=0; q<tile; ++q) {
            float av[3], bv[5];
            #pragma unroll
            for (int i=0; i<3; ++i) av[i]=left[q][row+8*i];
            #pragma unroll
            for (int j=0; j<5; ++j) bv[j]=right[q][col+16*j];
            #pragma unroll
            for (int i=0; i<3; ++i)
                #pragma unroll
                for (int j=0; j<5; ++j) accum[i][j]+=av[i]*bv[j];
        }
        __syncthreads();
    }
    partial+=(int64_t)blockIdx.x*24*75;
    #pragma unroll
    for (int i=0; i<3; ++i)
        #pragma unroll
        for (int j=0; j<5; ++j)
            if (col+16*j<75) partial[(row+8*i)*75+col+16*j]=accum[i][j];
}

API int hy_rgb_dweight_splitk(const float* a, const float* b, float* out, float* partial,
                       int k, int slices, void* stream) {
    cudaStream_t s=(cudaStream_t)stream;
    rgb_dweight_partials<<<slices,128,0,s>>>(a,b,partial,k);
    cudaError_t status=cudaGetLastError();
    if (status!=cudaSuccess) return (int)status;
    gemm_splitk_reduce<<<(24*75+127)/128,128,0,s>>>(partial,out,24*75,slices);
    return (int)cudaGetLastError();
}

// One block covers a rectangular part of the 36 x 600 weight gradient.
template<int Rows, int Cols, bool FromImages, bool Generic=false>
__global__ void conv2_weight_tiles(const float* a, const float* b, float* dst, int k,
                                   int rows=36, int cols=600) {
    if (!Generic) {rows=36;cols=600;}
    constexpr int KTile=16;
    __shared__ float lhs[KTile][Rows+1], rhs[KTile][Cols];
    int tid=threadIdx.x, warp=tid/32, lane=tid%32;
    int row0=Rows*blockIdx.y, col0=Cols*blockIdx.x;
    int tiles=(k+KTile-1)/KTile;
    int begin=KTile*((int64_t)tiles*blockIdx.z/gridDim.z);
    int end=min(k,(int)(KTile*((int64_t)tiles*(blockIdx.z+1)/gridDim.z)));
    float accum[Rows/4][Cols/32]={};
    for (int base=begin; base<end; base+=KTile) {
        for (int i=tid; i<Rows*KTile; i+=128) {
            int row=i/KTile, q=i%KTile;
            int p=base+q;
            int64_t index=FromImages ? (p/658*36+row0+row)*658+p%658 : (int64_t)(row0+row)*k+p;
            lhs[q][row]=(p<k && row0+row<rows) ? a[index] : 0.f;
        }
        for (int i=tid; i<KTile*Cols; i+=128) {
            int q=i/Cols, col=i%Cols;
            int p=base+q, tap=col0+col;
            int64_t index=FromImages ? ((p/658*24+tap/25)*31+p/47%14*2+tap/5%5)*98+p%47*2+tap%5
                                     : (int64_t)p*cols+tap;
            rhs[q][col]=(p<k && tap<cols) ? b[index] : 0.f;
        }
        __syncthreads();
        #pragma unroll
        for (int q=0; q<KTile; ++q) {
            float left[Rows/4], right[Cols/32];
            #pragma unroll
            for (int i=0; i<Rows/4; ++i) left[i]=lhs[q][warp+4*i];
            #pragma unroll
            for (int j=0; j<Cols/32; ++j) right[j]=rhs[q][lane+32*j];
            #pragma unroll
            for (int i=0; i<Rows/4; ++i)
                #pragma unroll
                for (int j=0; j<Cols/32; ++j) accum[i][j]+=left[i]*right[j];
        }
        __syncthreads();
    }
    dst+=(int64_t)blockIdx.z*rows*cols;
    #pragma unroll
    for (int i=0; i<Rows/4; ++i)
        #pragma unroll
        for (int j=0; j<Cols/32; ++j) {
            int col=col0+lane+32*j;
            int row=row0+warp+4*i;
            if (row<rows && col<cols) dst[row*cols+col]=accum[i][j];
        }
}

API int hy_dweight_splitk(const float* a,const float* b,float* out,float* partial,
                          int m,int n,int k,int slices,void* stream) {
    cudaStream_t s=(cudaStream_t)stream;
    conv2_weight_tiles<16,64,false,true><<<dim3((n+63)/64,(m+15)/16,slices),128,0,s>>>(a,b,partial,k,m,n);
    cudaError_t status=cudaGetLastError();
    if (status!=cudaSuccess) return (int)status;
    gemm_splitk_reduce<<<(m*n+127LL)/128,128,0,s>>>(partial,out,m*n,slices);
    return (int)cudaGetLastError();
}

template<int Cols, bool FromImages>
static int conv2_weight_product(const float* a, const float* b, float* out, float* partial,
                                int k, int slices, void* stream) {
    cudaStream_t s=(cudaStream_t)stream;
    float* dst=slices==1 ? out : partial;
    conv2_weight_tiles<36,Cols,FromImages><<<dim3((600+Cols-1)/Cols,1,slices),128,0,s>>>(a,b,dst,k);
    cudaError_t status=cudaGetLastError();
    if (slices==1 || status!=cudaSuccess) return (int)status;
    gemm_splitk_reduce<<<(36*600+127)/128,128,0,s>>>(partial,out,36*600,slices);
    return (int)cudaGetLastError();
}

API int hy_conv2_dweight(const float* a, const float* b, float* out, float* partial,
                         int k, int slices, void* stream) {
    return conv2_weight_product<64,false>(a,b,out,partial,k,slices,stream);
}

API int hy_conv2_image_dweight(const float* gy, const float* x, float* out, float* partial,
                               int k, int slices, void* stream) {
    return conv2_weight_product<128,true>(gy,x,out,partial,k,slices,stream);
}

// Form gradient columns directly from OIHW weights and NCHW cotangents.
// A thread block holds the complete channel reduction in shared memory.
template<int Cols, int channels, int taps, int spatial>
__global__ void input_gradient_columns(const float* gy, const float* weights,
                                       float* columns, int batch) {
    constexpr int rows=32;
    __shared__ float left[channels][rows+1], right[channels][Cols];
    int tid=threadIdx.x, lane=tid%32, warp=tid/32;
    int row=blockIdx.y*rows, pos=blockIdx.x*Cols, count=batch*spatial;
    for (int i=tid; i<channels*rows; i+=128) {
        int ch=i/rows, tap=row+i%rows;
        left[ch][i%rows]=tap<taps ? weights[ch*taps+tap] : 0.f;
    }
    for (int i=tid; i<channels*Cols; i+=128) {
        int ch=i/Cols, p=pos+i%Cols;
        right[ch][i%Cols]=p<count ? gy[(p/spatial*channels+ch)*spatial+p%spatial] : 0.f;
    }
    __syncthreads();
    float sums[rows/4][Cols/32]={};
    #pragma unroll
    for (int ch=0; ch<channels; ++ch) {
        #pragma unroll
        for (int i=0; i<rows/4; ++i)
            #pragma unroll
            for (int j=0; j<Cols/32; ++j)
                sums[i][j]=fmaf(left[ch][warp+4*i],right[ch][lane+32*j],sums[i][j]);
    }
    #pragma unroll
    for (int i=0; i<rows/4; ++i)
        #pragma unroll
        for (int j=0; j<Cols/32; ++j) {
            int tap=row+warp+4*i, p=pos+lane+32*j;
            if (tap<taps && p<count) columns[tap*count+p]=sums[i][j];
        }
}

template<int Cols, int Channels, int Taps, int Spatial>
static int launch_input_columns(const float* gy, const float* weights, float* columns,
                                int batch, void* stream) {
    dim3 grid((batch*Spatial+Cols-1)/Cols,(Taps+31)/32);
    input_gradient_columns<Cols,Channels,Taps,Spatial><<<grid,128,0,(cudaStream_t)stream>>>(gy,weights,columns,batch);
    return (int)cudaGetLastError();
}

API int hy_conv2_input_columns(const float* gy, const float* weights, float* columns,
                               int batch, void* stream) {
    if (batch<=4)
        return launch_input_columns<64,36,600,658>(gy,weights,columns,batch,stream);
    return launch_input_columns<128,36,600,658>(gy,weights,columns,batch,stream);
}

API int hy_conv3_input_columns(const float* gy, const float* weights, float* columns,
                               int batch, void* stream) {
    return launch_input_columns<64,48,900,110>(gy,weights,columns,batch,stream);
}

API int hy_conv4_input_columns(const float* gy, const float* weights, float* columns,
                               int batch, void* stream) {
    return launch_input_columns<64,64,432,60>(gy,weights,columns,batch,stream);
}

API int hy_conv5_input_columns(const float* gy, const float* weights, float* columns,
                               int batch, void* stream) {
    return launch_input_columns<64,64,576,18>(gy,weights,columns,batch,stream);
}

// Without a backward consumer for patch columns, read overlapping windows once.
__global__ void conv2_valid_strip(const float* x, const float* weights, const float* bias, float* out) {
    constexpr int positions=16, width=2*positions+3;
    __shared__ float image[2][5][width], weight[50][37];
    int tid=threadIdx.x, lane=tid%16, group=tid/16;
    int x0=blockIdx.x*positions, y=blockIdx.y, n=blockIdx.z;
    float sums[5]={};
    for (int input=0; input<24; input+=2) {
        for (int i=tid; i<2*5*width; i+=128) {
            int c=i/(5*width), dy=i/width%5, dx=i%width;
            image[c][dy][dx]=x0*2+dx<98 ? x[((n*24+input+c)*31+y*2+dy)*98+x0*2+dx] : 0.f;
        }
        for (int i=tid; i<36*50; i+=128) {
            int f=i/50, q=i%50;
            weight[q][f]=weights[(f*24+input)*25+q];
        }
        __syncthreads();
        #pragma unroll
        for (int q=0; q<50; ++q) {
            float value=image[q/25][q/5%5][lane*2+q%5];
            #pragma unroll
            for (int j=0; j<5; ++j) {
                int f=group+j*8;
                if (f<36) sums[j]=fmaf(value,weight[q][f],sums[j]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int j=0; j<5; ++j) {
        int f=group+j*8;
        if (f<36 && x0+lane<47)
            out[((n*36+f)*14+y)*47+x0+lane]=sums[j]+(bias ? bias[f] : 0.f);
    }
}

API int hy_conv2_valid(const float* x, const float* weights, const float* bias, float* out,
                       int batch, void* stream) {
    conv2_valid_strip<<<dim3(3,14,batch),128,0,(cudaStream_t)stream>>>(x,weights,bias,out);
    return (int)cudaGetLastError();
}
