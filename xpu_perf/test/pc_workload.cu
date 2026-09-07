// pc_workload.cu — the same transformer block as pm_workload, but sampling warp
// PCs instead of performance counters, in CONTINUOUS mode (kernels stay
// concurrent, so the timing is not distorted).
//
// Continuous mode sets correlationId to 0 — with several kernels in flight the
// hardware cannot say which launch a sample belongs to. What it does give is
// functionName + pcOffset, so a sample can be attributed to a kernel by name,
// and through that kernel to the CPU callchain the Activity trace recorded.
// The flamegraph then goes one level deeper than Activity alone: past the
// kernel, into its instruction offsets.
//
//   nvcc -g -lineinfo -Xcompiler -O0,-g,-fno-omit-frame-pointer,-fno-optimize-sibling-calls \
//        -I/usr/local/cuda/include test/pc_workload.cu -o test/pc_workload -lcupti -lcuda
//   gpuperf record -- test/pc_workload 300
#include <cupti_pcsampling.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <map>
#include <string>
#include "../include/gpuperf.h"

#define CK(x) do{cudaError_t e=(x); if(e!=cudaSuccess){ \
  fprintf(stderr,"CUDA %s:%d %s\n",#x,__LINE__,cudaGetErrorString(e)); exit(1);} }while(0)
static bool R(CUptiResult r,const char* w,bool fatal=true){
  if(r==CUPTI_SUCCESS) return true; const char* s=nullptr; cuptiGetResultString(r,&s);
  fprintf(stderr,"  %s %s -> %s\n",fatal?"FAIL":"warn",w,s?s:"?");
  if(fatal) exit(1); return false; }

constexpr int N=1024, D=64, H=8;

__global__ void layernorm_kernel(const float* __restrict__ x,float* __restrict__ y,int rows,int d){
  int r=blockIdx.x*blockDim.x+threadIdx.x; if(r>=rows) return;
  const float* xr=x+(size_t)r*d; float* yr=y+(size_t)r*d;
  float m=0; for(int i=0;i<d;++i) m+=xr[i]; m/=d;
  float v=0; for(int i=0;i<d;++i){float t=xr[i]-m; v+=t*t;} v/=d;
  float inv=rsqrtf(v+1e-5f);
  for(int i=0;i<d;++i) yr[i]=(xr[i]-m)*inv;
}
__global__ void flash_attn_kernel(const float* __restrict__ Q,const float* __restrict__ K,
                                  const float* __restrict__ V,float* __restrict__ O,
                                  int n,int d,float scale){
  int h=blockIdx.y, i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return;
  const float* q=Q+((size_t)h*n+i)*d;
  float qr[D],o[D];
  for(int t=0;t<d;++t){qr[t]=q[t]*scale; o[t]=0;}
  float m=-1e30f,l=0;
  for(int j=0;j<n;++j){
    const float* k=K+((size_t)h*n+j)*d; const float* v=V+((size_t)h*n+j)*d;
    float s=0; for(int t=0;t<d;++t) s+=qr[t]*k[t];
    float m2=fmaxf(m,s), c=__expf(m-m2), p=__expf(s-m2);
    l=l*c+p; for(int t=0;t<d;++t) o[t]=o[t]*c+p*v[t]; m=m2;
  }
  float* out=O+((size_t)h*n+i)*d; for(int t=0;t<d;++t) out[t]=o[t]/l;
}
__global__ void residual_add_kernel(const float* __restrict__ a,const float* __restrict__ b,
                                    float* __restrict__ o,int n){
  int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) o[i]=a[i]+b[i];
}
struct Bufs{ float *x,*xn,*o,*r; };
__attribute__((noinline)) static void layernorm_step(const Bufs& b){
  int rows=H*N,th=256,bl=(rows+th-1)/th;
  layernorm_kernel<<<bl,th>>>(b.x,b.xn,rows,D); CK(cudaGetLastError()); }
__attribute__((noinline)) static void attention_step(const Bufs& b){
  dim3 th(128),bl((N+127)/128,H);
  flash_attn_kernel<<<bl,th>>>(b.xn,b.xn,b.xn,b.o,N,D,1.0f/sqrtf((float)D)); CK(cudaGetLastError()); }
__attribute__((noinline)) static void residual_step(const Bufs& b){
  int n=H*N*D,th=256,bl=(n+th-1)/th;
  residual_add_kernel<<<bl,th>>>(b.o,b.x,b.r,n); CK(cudaGetLastError()); }

// ---- PC sampling ----------------------------------------------------------
static CUpti_PCSamplingData g_d{};
static size_t g_numStall=0;
// name -> pcOffset -> samples
static std::map<std::string,std::map<uint64_t,uint64_t>> g_agg;
static uint64_t g_total=0, g_dropped=0; static int g_full=0;

// Drain until the buffer reports nothing left. One GetData returns at most
// collectNumPcs entries; remainingNumPcs says whether to come back.
static void drain(){
  CUcontext ctx; cuCtxGetCurrent(&ctx);
  for(int guard=0; guard<10000; ++guard){
    CUpti_PCSamplingGetDataParams gp={CUpti_PCSamplingGetDataParamsSize};
    gp.ctx=ctx; gp.pcSamplingData=&g_d;
    if(!R(cuptiPCSamplingGetData(&gp),"GetData",false)) return;
    if(g_d.hardwareBufferFull) g_full=1;
    g_dropped += g_d.droppedSamples;
    for(size_t i=0;i<g_d.totalNumPcs;++i){
      auto& p=g_d.pPcData[i];
      uint64_t s=0; for(size_t k=0;k<p.stallReasonCount;++k) s+=p.stallReason[k].samples;
      g_agg[p.functionName?p.functionName:"?"][p.pcOffset]+=s;
      g_total+=s;
    }
    if(g_d.totalNumPcs==0 || g_d.remainingNumPcs==0) return;
  }
}
static void pc_begin(uint32_t period,uint32_t sleepMs){
  CUcontext ctx; cuCtxGetCurrent(&ctx);
  CUpti_PCSamplingEnableParams ep={CUpti_PCSamplingEnableParamsSize}; ep.ctx=ctx;
  R(cuptiPCSamplingEnable(&ep),"Enable");
  CUpti_PCSamplingGetNumStallReasonsParams np={CUpti_PCSamplingGetNumStallReasonsParamsSize};
  np.ctx=ctx; np.numStallReasons=&g_numStall; R(cuptiPCSamplingGetNumStallReasons(&np),"NumStall");
  const size_t NPC=100000;
  g_d.size=sizeof(CUpti_PCSamplingData); g_d.collectNumPcs=NPC;
  g_d.pPcData=(CUpti_PCSamplingPCData*)calloc(NPC,sizeof(CUpti_PCSamplingPCData));
  for(size_t i=0;i<NPC;++i) g_d.pPcData[i].stallReason=
    (CUpti_PCSamplingStallReason*)calloc(g_numStall,sizeof(CUpti_PCSamplingStallReason));
  CUpti_PCSamplingConfigurationInfo c[6]={};
  c[0].attributeType=CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_COLLECTION_MODE;
  c[0].attributeData.collectionModeData.collectionMode=CUPTI_PC_SAMPLING_COLLECTION_MODE_CONTINUOUS;
  c[1].attributeType=CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_SAMPLING_PERIOD;
  c[1].attributeData.samplingPeriodData.samplingPeriod=period;
  // 헤더가 지시하는 버퍼 부족 처방 그대로: 큰 하드웨어 버퍼 + 짧은 워커 sleep.
  c[2].attributeType=CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_HARDWARE_BUFFER_SIZE;
  c[2].attributeData.hardwareBufferSizeData.hardwareBufferSize=1024ull*1024*1024;
  c[3].attributeType=CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_SCRATCH_BUFFER_SIZE;
  c[3].attributeData.scratchBufferSizeData.scratchBufferSize=256*1024*1024;
  c[4].attributeType=CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_WORKER_THREAD_PERIODIC_SLEEP_SPAN;
  c[4].attributeData.workerThreadPeriodicSleepSpanData.workerThreadPeriodicSleepSpan=sleepMs;
  c[5].attributeType=CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_SAMPLING_DATA_BUFFER;
  c[5].attributeData.samplingDataBufferData.samplingDataBuffer=&g_d;
  CUpti_PCSamplingConfigurationInfoParams p={CUpti_PCSamplingConfigurationInfoParamsSize};
  p.ctx=ctx; p.numAttributes=6; p.pPCSamplingConfigurationInfo=c;
  R(cuptiPCSamplingSetConfigurationAttribute(&p),"SetConfig");
  fprintf(stderr,"[pc] continuous, period=2^%u cycles, worker sleep=%u ms, stallReasons=%zu\n",
          period,sleepMs,g_numStall);
}
static void pc_end(const char* out){
  drain();
  CUcontext ctx; cuCtxGetCurrent(&ctx);
  CUpti_PCSamplingDisableParams dp={CUpti_PCSamplingDisableParamsSize}; dp.ctx=ctx;
  R(cuptiPCSamplingDisable(&dp),"Disable",false);
  FILE* f=fopen(out,"w"); size_t lines=0;
  for(auto& kv:g_agg) for(auto& pc:kv.second){
    fprintf(f,"{\"fn\":\"%s\",\"pc\":%llu,\"n\":%llu}\n",
            kv.first.c_str(),(unsigned long long)pc.first,(unsigned long long)pc.second);
    ++lines; }
  fclose(f);
  fprintf(stderr,"[pc] %llu samples over %zu PCs in %zu functions (dropped %llu, bufferFull=%d) -> %s\n",
          (unsigned long long)g_total,lines,g_agg.size(),(unsigned long long)g_dropped,g_full,out);
}

__attribute__((noinline)) static void transformer_block(const Bufs& b,int iter){
  char tag[48]; snprintf(tag,sizeof tag,"req:%d:B:block",iter); GPUPERF_MARK(tag);
  layernorm_step(b); attention_step(b); residual_step(b);
  CK(cudaDeviceSynchronize());
  snprintf(tag,sizeof tag,"req:%d:E",iter); GPUPERF_MARK(tag);
  if((iter%20)==19) drain();      // 버퍼가 차기 전에 비운다
}
__attribute__((noinline)) static void run_model(const Bufs& b,int iters){
  for(int i=0;i<iters;++i) transformer_block(b,i);
}
int main(int argc,char** argv){
  int iters=argc>1?atoi(argv[1]):300;
  uint32_t period=argc>2?atoi(argv[2]):8;
  uint32_t sleepMs=argc>3?atoi(argv[3]):1;
  const char* out=argc>4?argv[4]:"/tmp/pc_samples.jsonl";
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p,0));
  printf("device: %s | iters=%d\n",p.name,iters);
  size_t n=(size_t)H*N*D; std::vector<float> hx(n); srand(1);
  for(auto& v:hx) v=(rand()/(float)RAND_MAX)*2.f-1.f;
  Bufs b;
  CK(cudaMalloc(&b.x,n*4)); CK(cudaMalloc(&b.xn,n*4));
  CK(cudaMalloc(&b.o,n*4)); CK(cudaMalloc(&b.r,n*4));
  CK(cudaMemcpy(b.x,hx.data(),n*4,cudaMemcpyHostToDevice));
  pc_begin(period,sleepMs);
  run_model(b,iters);
  pc_end(out);
  printf("pc_workload done: %d iters\n",iters);
  return 0;
}
