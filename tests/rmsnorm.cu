// Compile as plain C++ for a CPU-only packing and arithmetic check.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
using Bits = std::uint16_t;
constexpr unsigned width = 2048;
constexpr float epsilon = 1e-6f;
static Bits pack(float x) {
    std::uint32_t u;
    std::memcpy(&u, &x, sizeof u);
    return Bits((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
static float unpack(Bits b) {
    std::uint32_t u = std::uint32_t(b) << 16;
    float x;
    std::memcpy(&x, &u, sizeof x);
    return x;
}
static void require(bool ok, const char* message) {
    if (!ok) { std::fprintf(stderr, "%s\n", message); std::exit(1); }
}
static void reference(const Bits* input, const Bits* weights, Bits* out) {
    double sum = 0;
    for (unsigned i=0; i<width; ++i) {
        double x = unpack(input[i]);
        sum += x*x;
    }
    const double scale = 1.0/std::sqrt(sum/width + epsilon);
    for (unsigned i=0; i<width; ++i)
        out[i] = pack(float(unpack(input[i])*scale*unpack(weights[i])));
}
static void check(const std::vector<Bits>& got, const std::vector<Bits>& ref, unsigned rows) {
    for (unsigned i=0; i<rows*width; ++i) {
        require(std::isfinite(unpack(got[i])), "nonfinite result");
        require(std::abs(int(got[i])-int(ref[i]))<=1, "more than one BF16 step from CPU");
    }
    for (unsigned i=rows*width; i<got.size(); ++i)
        require(got[i]==0xa5a5, "tail guard overwritten");
}

#ifdef __CUDACC__
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#define GPU(expr) do { auto status = (expr); if (int(status)!=0) { \
    std::fprintf(stderr,"%s failed (%d)\n",#expr,int(status)); std::exit(1); } } while(0)

// Standalone CUDA control with matching vector IO and reduction order.
extern "C" __global__ void control(const __nv_bfloat16* x, const __nv_bfloat16* w,
                        float eps, __nv_bfloat16* y, unsigned rows) {
    if (blockIdx.x>=rows) return;
    unsigned t=threadIdx.x, index=blockIdx.x*256+t;
    uint4 a=reinterpret_cast<const uint4*>(x)[index];
    uint4 b=reinterpret_cast<const uint4*>(w)[t];
    float sum=0, v[8];
    #pragma unroll
    for (int j=0;j<8;++j) {
        v[j]=__bfloat162float(reinterpret_cast<__nv_bfloat16*>(&a)[j]);
        sum=fmaf(v[j],v[j],sum);
    }
    __shared__ float partial[8];
    for(int d=16;d;d/=2) sum+=__shfl_xor_sync(0xffffffff,sum,d);
    unsigned lane=t%32;
    if (!lane) partial[t/32]=sum;
    __syncthreads();
    sum=lane<8 ? partial[lane] : 0;
    for(int d=4;d;d/=2) sum+=__shfl_xor_sync(0xffffffff,sum,d);
    float inv=rsqrtf(fmaf(__shfl_sync(0xffffffff,sum,0),1.f/2048,eps));
    uint4 result;
    #pragma unroll
    for(int j=0;j<8;++j)
        reinterpret_cast<__nv_bfloat16*>(&result)[j]=__float2bfloat16_rn(
            v[j]*inv*__bfloat162float(reinterpret_cast<__nv_bfloat16*>(&b)[j]));
    reinterpret_cast<uint4*>(y)[index]=result;
}

static void trial(CUmodule module, CUmodule native, const std::vector<Bits>& x, const std::vector<Bits>& w,
                  const std::vector<Bits>& ref, unsigned rows) {
    __nv_bfloat16 *in, *weights, *out;
    size_t size=ref.size()*sizeof(Bits);
    GPU(cudaMalloc(&in,size));
    GPU(cudaMalloc(&weights,width*sizeof(Bits)));
    GPU(cudaMalloc(&out,size));
    GPU(cudaMemcpy(in,x.data(),size,cudaMemcpyHostToDevice));
    GPU(cudaMemcpy(weights,w.data(),width*sizeof(Bits),cudaMemcpyHostToDevice));
    float eps=epsilon;
    void* args[]={&in,&weights,&eps,&out,&rows};
    CUfunction fn[3];
    GPU(cuModuleGetFunction(&fn[0],native,"control"));
    GPU(cuModuleGetFunction(&fn[1],module,"rmsnorm_2048"));
    GPU(cuModuleGetFunction(&fn[2],module,"rmsnorm_2048_pdl"));
    auto launch=[&](int variant,unsigned blocks) {
        GPU(cuLaunchKernel(fn[variant],blocks,1,1,256,1,1,0,nullptr,args,nullptr));
    };
    std::vector<Bits> got(ref.size()),baseline;
    for(int i=0;i<3;i++) {
        GPU(cudaMemset(out,0xa5,size));
        launch(i,rows+1);
        GPU(cudaMemcpy(got.data(),out,size,cudaMemcpyDeviceToHost));
        check(got,ref,rows);
        if (!i) baseline=got;
        else require(got==baseline,"CUDA and PTX differ");
    }
    if (rows) {
        cudaEvent_t start,end;
        GPU(cudaEventCreate(&start));
        GPU(cudaEventCreate(&end));
        for(int i=0;i<3;i++) for(int j=0;j<20;j++) launch(i,rows);
        GPU(cudaDeviceSynchronize());
        for(int round=0;round<9;round++) for(int j=0;j<3;j++) {
            int v=(j+round)%3;
            GPU(cudaEventRecord(start));
            for(int k=0;k<200;k++) launch(v,rows);
            GPU(cudaEventRecord(end));
            GPU(cudaEventSynchronize(end));
            float ms;
            GPU(cudaEventElapsedTime(&ms,start,end));
            std::printf("%u,%d,%s,%.5f\n",rows,round,v==0?"cuda":v==1?"blood":"blood_pdl",ms*5);
        }
        GPU(cudaEventDestroy(start));
        GPU(cudaEventDestroy(end));
    }
    GPU(cudaFree(out));
    GPU(cudaFree(weights));
    GPU(cudaFree(in));
}
#endif

int main(int argc,char** argv) {
    require(pack(1.00390625f)==0x3f80 && pack(1.01171875f)==0x3f82,"ties to even");
    require(pack(-1.f)==0xbf80 && unpack(0x3f80)==1.f,"BF16 conversion");
#ifdef __CUDACC__
    require(argc==3,"pass the Blood and control cubins");
    GPU(cudaSetDevice(0));
    cudaDeviceProp dev{};
    GPU(cudaGetDeviceProperties(&dev,0));
    require(dev.major==12 && dev.minor==0,"requires SM120");
    CUmodule module,native;
    GPU(cuModuleLoad(&native,argv[2]));
    GPU(cuModuleLoad(&module,argv[1]));
    std::puts("rows,round,variant,us_per_launch");
#else
    (void)argc; (void)argv;
#endif
    std::mt19937 rng(120);
    auto value=[&](){ return pack((int(rng()%65537)-32768)/8192.f); };
    for(unsigned rows:{0u,1u,2u,7u,8u,13u,257u}) {
        std::vector<Bits> x((rows+1)*width),w(width),ref(x.size(),0xa5a5),sim=ref;
        for(auto& weight:w) weight=value();
        for(unsigned r=0;r<rows;r++) {
            unsigned off=r*width;
            float sums[256]={};
            for(unsigned i=0;i<width;i++) {
                Bits b=value();
                if (r==1) b=0;
                if (r==2) b=pack(i==width-1?128.f:0.f);
                if (r==3) b=pack(1e-7f);
                x[off+i]=b;
                float z=unpack(b);
                sums[i/8]=std::fma(z,z,sums[i/8]);
            }
            reference(x.data()+off,w.data(),ref.data()+off);
            for(int d:{16,8,4,2,1}) for(int t=0;t<256;t++) if(!(t&d)) sums[t]+=sums[t+d];
            for(int d:{128,64,32}) for(int t=0;t<d;t+=32) sums[t]+=sums[t+d];
            float inv=1.f/std::sqrt(std::fma(sums[0],1.f/width,epsilon));
            for(unsigned i=0;i<width;i++) sim[off+i]=pack(unpack(x[off+i])*inv*unpack(w[i]));
        }
        check(sim,ref,rows);
#ifdef __CUDACC__
        trial(module,native,x,w,ref,rows);
#endif
    }
#ifdef __CUDACC__
    GPU(cuModuleUnload(module));
    GPU(cuModuleUnload(native));
#endif
    std::fprintf(stderr,"reference checks passed\n");
}
