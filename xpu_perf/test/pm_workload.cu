// pm_workload.cu — a longer, mixed workload that also samples GPU performance
// counters itself, so one run yields two views of the same kernels:
//
//   Activity (from the gpuperf preload)  — who launched what, and for how long
//   PM samples (from this file)          — how busy the SMs were, sampled in time
//
// Both carry CUPTI-clock timestamps, so a PM sample can be attributed to the
// kernel that was running when it was taken, and through that kernel to the CPU
// callchain that launched it. That turns a metric timeseries into something a
// flamegraph can weight by.
//
//   nvcc -g -lineinfo -Xcompiler -O0,-g,-fno-omit-frame-pointer,-fno-optimize-sibling-calls \
//        -I/usr/local/cuda/include test/pm_workload.cu -o test/pm_workload \
//        -lcupti -lcuda
//   gpuperf record -- test/pm_workload 300
#include <cupti_target.h>
#include <cupti_profiler_target.h>
#include <cupti_profiler_host.h>
#include <cupti_pmsampling.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "../include/gpuperf.h"

#define CK(x) do{cudaError_t e=(x); if(e!=cudaSuccess){ \
  fprintf(stderr,"CUDA %s:%d %s\n",#x,__LINE__,cudaGetErrorString(e)); exit(1);} }while(0)
static bool PR(CUptiResult r,const char* w,bool fatal=true){
  if(r==CUPTI_SUCCESS) return true;
  const char* s=nullptr; cuptiGetResultString(r,&s);
  fprintf(stderr,"  %s %s -> %s\n", fatal?"FAIL":"warn", w, s?s:"?");
  if(fatal) exit(1);
  return false;
}

constexpr int N = 1024, D = 64, H = 8;

// Three kernels with deliberately different SM behaviour, so the two
// flamegraphs have something to disagree about.
__global__ void layernorm_kernel(const float* __restrict__ x, float* __restrict__ y, int rows, int d){
  int r=blockIdx.x*blockDim.x+threadIdx.x; if(r>=rows) return;
  const float* xr=x+(size_t)r*d; float* yr=y+(size_t)r*d;
  float m=0; for(int i=0;i<d;++i) m+=xr[i]; m/=d;
  float v=0; for(int i=0;i<d;++i){float t=xr[i]-m; v+=t*t;} v/=d;
  float inv=rsqrtf(v+1e-5f);
  for(int i=0;i<d;++i) yr[i]=(xr[i]-m)*inv;
}
// compute-dense: one thread per query row, online softmax over all keys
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
// memory-bound: strided copy, low arithmetic intensity
__global__ void residual_add_kernel(const float* __restrict__ a,const float* __restrict__ b,
                                    float* __restrict__ o,int n){
  int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) o[i]=a[i]+b[i];
}

struct Bufs{ float *x,*xn,*o,*r; };

__attribute__((noinline)) static void layernorm_step(const Bufs& b){
  int rows=H*N, th=256, bl=(rows+th-1)/th;
  layernorm_kernel<<<bl,th>>>(b.x,b.xn,rows,D); CK(cudaGetLastError());
}
__attribute__((noinline)) static void attention_step(const Bufs& b){
  dim3 th(128), bl((N+127)/128,H);
  flash_attn_kernel<<<bl,th>>>(b.xn,b.xn,b.xn,b.o,N,D,1.0f/sqrtf((float)D)); CK(cudaGetLastError());
}
__attribute__((noinline)) static void residual_step(const Bufs& b){
  int n=H*N*D, th=256, bl=(n+th-1)/th;
  residual_add_kernel<<<bl,th>>>(b.o,b.x,b.r,n); CK(cudaGetLastError());
}
__attribute__((noinline)) static void transformer_block(const Bufs& b,int iter){
  char tag[48];
  snprintf(tag,sizeof tag,"req:%d:B:block",iter); GPUPERF_MARK(tag);
  layernorm_step(b); attention_step(b); residual_step(b);
  CK(cudaDeviceSynchronize());
  snprintf(tag,sizeof tag,"req:%d:E",iter); GPUPERF_MARK(tag);
}
__attribute__((noinline)) static void run_model(const Bufs& b,int iters){
  for(int i=0;i<iters;++i) transformer_block(b,i);
}

// ---- PM sampling -----------------------------------------------------------
static const char* kMetrics[] = {"sm__cycles_active.avg", "gpu__time_duration.sum"};
static CUpti_PmSampling_Object* g_pm=nullptr;
static std::vector<uint8_t> g_cfg;

static void pm_begin(uint64_t interval_ns){
  CUpti_Profiler_Initialize_Params ip={CUpti_Profiler_Initialize_Params_STRUCT_SIZE};
  PR(cuptiProfilerInitialize(&ip),"ProfilerInitialize");
  char chip[64]={0};
  { CUpti_Device_GetChipName_Params p={CUpti_Device_GetChipName_Params_STRUCT_SIZE};
    p.deviceIndex=0; PR(cuptiDeviceGetChipName(&p),"GetChipName");
    snprintf(chip,sizeof chip,"%s",p.pChipName); }
  CUpti_Profiler_Host_Initialize_Params hp={CUpti_Profiler_Host_Initialize_Params_STRUCT_SIZE};
  hp.profilerType=CUPTI_PROFILER_TYPE_PM_SAMPLING; hp.pChipName=chip;
  PR(cuptiProfilerHostInitialize(&hp),"HostInitialize");
  CUpti_Profiler_Host_ConfigAddMetrics_Params cm={CUpti_Profiler_Host_ConfigAddMetrics_Params_STRUCT_SIZE};
  cm.pHostObject=hp.pHostObject; cm.ppMetricNames=kMetrics; cm.numMetrics=2;
  PR(cuptiProfilerHostConfigAddMetrics(&cm),"ConfigAddMetrics");
  CUpti_Profiler_Host_GetConfigImageSize_Params cs={CUpti_Profiler_Host_GetConfigImageSize_Params_STRUCT_SIZE};
  cs.pHostObject=hp.pHostObject; PR(cuptiProfilerHostGetConfigImageSize(&cs),"GetConfigImageSize");
  g_cfg.resize(cs.configImageSize);
  CUpti_Profiler_Host_GetConfigImage_Params ci={CUpti_Profiler_Host_GetConfigImage_Params_STRUCT_SIZE};
  ci.pHostObject=hp.pHostObject; ci.configImageSize=g_cfg.size(); ci.pConfigImage=g_cfg.data();
  PR(cuptiProfilerHostGetConfigImage(&ci),"GetConfigImage");

  CUpti_PmSampling_Enable_Params ep={CUpti_PmSampling_Enable_Params_STRUCT_SIZE};
  ep.deviceIndex=0; PR(cuptiPmSamplingEnable(&ep),"PmEnable"); g_pm=ep.pPmSamplingObject;
  CUpti_PmSampling_SetConfig_Params sp={CUpti_PmSampling_SetConfig_Params_STRUCT_SIZE};
  sp.pPmSamplingObject=g_pm; sp.configSize=g_cfg.size(); sp.pConfig=g_cfg.data();
  sp.hardwareBufferSize=512ull*1024*1024; sp.samplingInterval=interval_ns;
  sp.triggerMode=CUPTI_PM_SAMPLING_TRIGGER_MODE_GPU_TIME_INTERVAL;
  PR(cuptiPmSamplingSetConfig(&sp),"SetConfig");
  CUpti_PmSampling_Start_Params st={CUpti_PmSampling_Start_Params_STRUCT_SIZE};
  st.pPmSamplingObject=g_pm; PR(cuptiPmSamplingStart(&st),"Start");
  fprintf(stderr,"[pm] sampling every %llu ns, metrics: %s, %s\n",
          (unsigned long long)interval_ns, kMetrics[0], kMetrics[1]);
}

static void pm_end(const char* out){
  CUpti_PmSampling_Stop_Params sto={CUpti_PmSampling_Stop_Params_STRUCT_SIZE};
  sto.pPmSamplingObject=g_pm; PR(cuptiPmSamplingStop(&sto),"Stop");
  CUpti_PmSampling_GetCounterDataSize_Params gs={CUpti_PmSampling_GetCounterDataSize_Params_STRUCT_SIZE};
  gs.pPmSamplingObject=g_pm; gs.pMetricNames=kMetrics; gs.numMetrics=2; gs.maxSamples=200000;
  PR(cuptiPmSamplingGetCounterDataSize(&gs),"GetCounterDataSize");
  std::vector<uint8_t> cd(gs.counterDataSize);
  CUpti_PmSampling_CounterDataImage_Initialize_Params cinit={CUpti_PmSampling_CounterDataImage_Initialize_Params_STRUCT_SIZE};
  cinit.pPmSamplingObject=g_pm; cinit.counterDataSize=cd.size(); cinit.pCounterData=cd.data();
  PR(cuptiPmSamplingCounterDataImageInitialize(&cinit),"CounterDataInit");
  CUpti_PmSampling_DecodeData_Params dd={CUpti_PmSampling_DecodeData_Params_STRUCT_SIZE};
  dd.pPmSamplingObject=g_pm; dd.pCounterDataImage=cd.data(); dd.counterDataImageSize=cd.size();
  PR(cuptiPmSamplingDecodeData(&dd),"DecodeData");
  CUpti_PmSampling_GetCounterDataInfo_Params gi={CUpti_PmSampling_GetCounterDataInfo_Params_STRUCT_SIZE};
  gi.pCounterDataImage=cd.data(); gi.counterDataImageSize=cd.size();
  PR(cuptiPmSamplingGetCounterDataInfo(&gi),"GetCounterDataInfo");

  FILE* f=fopen(out,"w");
  size_t n=gi.numPopulatedSamples, written=0;
  for(size_t i=0;i<n;++i){
    CUpti_PmSampling_CounterData_GetSampleInfo_Params si={CUpti_PmSampling_CounterData_GetSampleInfo_Params_STRUCT_SIZE};
    si.pPmSamplingObject=g_pm; si.pCounterDataImage=cd.data();
    si.counterDataImageSize=cd.size(); si.sampleIndex=i;
    if(!PR(cuptiPmSamplingCounterDataGetSampleInfo(&si),"GetSampleInfo",false)) continue;
    fprintf(f,"{\"i\":%zu,\"b\":%llu,\"e\":%llu}\n", i,
            (unsigned long long)si.startTimestamp,(unsigned long long)si.endTimestamp);
    ++written;
  }
  fclose(f);
  fprintf(stderr,"[pm] %zu samples (%zu total slots) -> %s\n", written, gi.numTotalSamples, out);
  CUpti_PmSampling_Disable_Params dp={CUpti_PmSampling_Disable_Params_STRUCT_SIZE};
  dp.pPmSamplingObject=g_pm; PR(cuptiPmSamplingDisable(&dp),"Disable",false);
}

int main(int argc,char** argv){
  int iters=argc>1?atoi(argv[1]):300;
  uint64_t interval=argc>2?atoll(argv[2]):200000;
  const char* pmout=argc>3?argv[3]:"/tmp/pm_samples.jsonl";
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p,0));
  printf("device: %s | iters=%d\n",p.name,iters);
  size_t n=(size_t)H*N*D;
  std::vector<float> hx(n); srand(1);
  for(auto& v:hx) v=(rand()/(float)RAND_MAX)*2.f-1.f;
  Bufs b;
  CK(cudaMalloc(&b.x,n*4)); CK(cudaMalloc(&b.xn,n*4));
  CK(cudaMalloc(&b.o,n*4)); CK(cudaMalloc(&b.r,n*4));
  CK(cudaMemcpy(b.x,hx.data(),n*4,cudaMemcpyHostToDevice));
  pm_begin(interval);
  run_model(b,iters);
  pm_end(pmout);
  printf("pm_workload done: %d iters\n",iters);
  return 0;
}
