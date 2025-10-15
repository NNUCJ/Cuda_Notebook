#include <stdio.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <float.h>

#define WARP_SIZE 32

bool CheckResult(float *src, float *dst, int N){
    for(int i=0; i<N; ++i){
        if(src[i] != dst[i]) {
            printf("src value is : %lf, dst value is : %lf, in %d", src[i], dst[i], i);
            return false;
        }
    }
    return true;
}

void softmax_cpu(float *src, float *dst, int rows, int cols){
    for(int r = 0; r < rows; ++r){
        float max_value = 0;
        float total_sum = 0;
        for(int c =0; c < cols; c++){
            max_value = max(src[r * cols + c], max_value);
        }
        for(int c=0; c<cols; c++){
            total_sum += exp(src[r * cols + c] - max_value);
            // total_sum += dst[r*cols + c];
        }
        for(int c=0; c<cols; c++){
            dst[r*cols + c] = exp(src[r * cols + c] - max_value) / total_sum;
        }
    }
}



template <const int kWarpSize = WARP_SIZE>
__device__ __forceinline__ float warp_reduce_max_fp32(float val){
#pragma unroll
    for(int mask = kWarpSize >> 1; mask >=1; mask >>= 1){
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, mask));
    }
    return val;
}

template <const int kWarpSize = WARP_SIZE>
__device__ __forceinline__ float warp_reduce_sum_fp32(float val){
#pragma unroll
    for(int mask = kWarpSize >> 1; mask >=1; mask >>= 1){
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

template <const int NUM_THREADS=256>
__device__ float block_reduce_max_fp32(float val){
    // 使用warp reduce, 先计算当前的线程数一共多少个warp
    constexpr int NUM_WARPS = (NUM_THREADS + WARP_SIZE - 1) / WARP_SIZE;
    int warp_id = threadIdx.x / WARP_SIZE; // 一个block 处理一行，当前线程属于第一个warp 
    int lane_id = threadIdx.x % WARP_SIZE; // 当前block 线程在所属warp 中的id

    static __shared__ float shared[NUM_WARPS];
    float value = warp_reduce_max_fp32<WARP_SIZE>(val);
    if(lane_id == 0){
        shared[warp_id] = value;
    }
    __syncthreads();
    value = (lane_id < NUM_WARPS) ? shared[lane_id]:-FLT_MAX;
    value = warp_reduce_max_fp32<NUM_WARPS>(value);
    value = __shfl_sync(0xffffffff, value, 0, 32);
    return value;
    
}


template <const int NUM_THREADS=256>
__device__ float block_reduce_sum_fp32(float val){
    // 使用warp reduce, 先计算当前的线程数一共多少个warp
    constexpr int NUM_WARPS = (NUM_THREADS + WARP_SIZE - 1) / WARP_SIZE;
    int warp_id = threadIdx.x / WARP_SIZE; // 一个block 处理一行，当前线程属于第一个warp 
    int lane_id = threadIdx.x % WARP_SIZE; // 当前block 线程在所属warp 中的id

    static __shared__ float shared[NUM_WARPS];
    float value = warp_reduce_sum_fp32<WARP_SIZE>(val);
    if (lane_id == 0) shared[warp_id]=value;
    __syncthreads();
    value = (lane_id < NUM_WARPS) ? shared[lane_id]:0.0f;
    value = warp_reduce_sum_fp32<NUM_WARPS>(value);
    value = __shfl_sync(0xffffffff, value, 0, 32);
    return value;
}

template <const int NUM_THREADS=256>
__global__ void safe_softmax_fp32_per_token_kernel(float *src, float *dst, int N){
    int tid = threadIdx.x;
    int gtid = blockIdx.x * blockDim.x + tid;

    // load data
    float val = (gtid < N) ? src[gtid] : -FLT_MAX;
    
    float max_value = block_reduce_max_fp32<NUM_THREADS>(val);
    float exp_value = (gtid < N)? expf(src[gtid] - max_value) : 0.0f;
    float exp_sum = block_reduce_sum_fp32<NUM_THREADS>(exp_value);
    if(gtid < N){
        dst[gtid] = exp_value / exp_sum;
    }
}


int main(){
    float milliseconds = 0;
    
    const int rows = 256;
    const int cols = 1024;
    const int N = rows * cols;

    float *src = (float *)malloc(sizeof(float) * N);
    float *d_src;
    cudaMalloc((void**) &d_src, N * sizeof(float));

    float *dst = (float *)malloc(sizeof(float) * N);
    float *d_dst;
    cudaMalloc((void**) &d_dst, N * sizeof(float));

    float *gt = (float *)malloc(sizeof(float) * N);
    
    for(int i=0; i<N; ++i){
        src[i] = 1;
    }

    softmax_cpu(src, gt, rows, cols);

    // data from host to device
    cudaMemcpy(d_src, src, N * sizeof(float), cudaMemcpyHostToDevice);
    dim3 grid(rows);
    dim3 block(cols);
    int repeat_times = 10;
    // create cuda event 
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    
    for(int i=0; i< repeat_times; ++i){
        /*
        run kernel
        */
       safe_softmax_fp32_per_token_kernel<cols><<<grid, block>>>(d_src, d_dst, N);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&milliseconds, start, stop);

    cudaMemcpy(dst, d_dst, N*sizeof(float), cudaMemcpyDeviceToHost);
    bool is_right = CheckResult(gt, dst, N);
    if(is_right){
        printf("the ans is right\n");
    }else{
        printf("the ans is wrong\n");
        for(int i=0;i<10;i++){
            printf("%lf, %lf\n",dst[i], gt[i]);
        }
        printf("\n");
    }
    printf("WarpSoftmax latency = %f ms\n", milliseconds/repeat_times);
    
    // 内存释放
    cudaFree(d_src);
    cudaFree(d_dst);
    free(src);
    free(gt);
    free(dst);
}