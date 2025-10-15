//warp shuffle
#include <bits/stdc++.h>
#include <cuda.h>
#include "cuda_runtime.h"

#define WarpSize 32
// reduce_warp_level latency = 1.330528 ms
template <int blockSize>
__device__ float WarpShuffle(float sum) {
    // __shfl_down_sync：前面的thread向后面的thread要数据
    // __shfl_up_sync: 后面的thread向前面的thread要数据
    /*
    1. 返回前面的thread向后面的thread要的数据，比如__shfl_down_sync(0xffffffff, sum, 16)那就是返回16号线程，17号线程的数据
    2. 使用warp shuffle指令的数据交换不会出现warp在shared memory上交换数据时的不一致现象，这一点是由GPU driver完成，故无需任何sync, 比如syncwarp
    3. 原先15-19行有5个if判断block size的大小，目前已经被移除，确认了一下__shfl_down_sync等warp shuffle指令可以handle一个block或一个warp的线程数量<32，不足32会自动填充0
    */
   sum += __shfl_down_sync(0xffffffff, sum, 16);
   sum += __shfl_down_sync(0xffffffff, sum, 8);
   sum += __shfl_down_sync(0xffffffff, sum, 4);
   sum += __shfl_down_sync(0xffffffff, sum, 2);
   sum += __shfl_down_sync(0xffffffff, sum, 1);
   return sum;
}

template <int kWarpSize = WarpSize>
__device__ __forceinline__ float warp_reduce_sum_f32(float val) {
#pragma unroll
  for (int mask = kWarpSize >> 1; mask >= 1; mask >>= 1) {
    val += __shfl_xor_sync(0xffffffff, val, mask);
  }
  return val;
}


template <int blockSize>
__global__ void reduce_warp_level(float *d_in,float *d_out, unsigned int n){
    float sum = 0; // 当前线程的私有寄存器，即每个线程都有一个名为sum的寄存器
   
    unsigned int tid = threadIdx.x;
    unsigned int gtid = blockIdx.x * blockDim.x + threadIdx.x ;
    // 分配的线程总数
    unsigned int total_thread_num = gridDim.x * blockDim.x;
    constexpr int  NUM_WARPS = (blockSize + WarpSize -1) / WarpSize;

    /*不显示的指定一个线程只处理2个元素，按照L22 的for循环来自动确定一个线程需要处理的元素*/
    for(int i = gtid; i < n; i+= total_thread_num){
        sum += d_in[i];
    }
    // 定义smem 用来存储每个block 中的每个warp 的sum
    __shared__ float warpsums[blockSize / WarpSize];
    
    // 当前的线程在warp 中的id
    const int laneid = tid % WarpSize;
    // 当前线程所在warp 在全局warp 范围内的ID 
    const int warpid = tid / WarpSize;
    
    /*
    对当前线程所在的warp 作warpshuffle操作，直接交换warp 内线程间的寄存器数据
    最终的返回结果被存在thread id 为0 的sum寄存器中
    */
    sum = warp_reduce_sum_f32<WarpSize>(sum);

    //判断线程id是否为0，为0才是我们想要的sum结果，然后存入所对应的warpid 
    if(laneid==0){
        warpsums[warpid] = sum;
    }
    __syncthreads();
    
    /*
    至此得到了每个warp sum结果
    接下来，在使用第一个warp (laneid 0-31)对所有warp 的reduce sum结果求和
    首先需要把warpsums 存入前blockdim.x / Warpsize 个线程的寄存器中
    接着继续做warpshuffle
    */
    sum = (tid < NUM_WARPS) ? warpsums[laneid]:0;
    // final reduce using first warp
    if(warpid ==0){
        sum = warp_reduce_sum_f32<NUM_WARPS>(sum);
    }
    if(tid == 0){
        d_out[blockIdx.x] = sum;
    }
   
}

bool CheckResult(float *out, float groudtruth, int n){
    float res = 0;
    for (int i = 0; i < n; i++){
        res += out[i];
    }
    if (res != groudtruth) {
        return false;
    }
    return true;
}

int main(){
    float milliseconds = 0;
    const int N = 25600000;
    cudaSetDevice(0);
    cudaDeviceProp deviceProp;
    cudaGetDeviceProperties(&deviceProp, 0);
    const int blockSize = 256;
    int GridSize = std::min((N + 256 - 1) / 256, deviceProp.maxGridSize[0]);
    //int GridSize = 100000;
    float *a = (float *)malloc(N * sizeof(float));
    float *d_a;
    cudaMalloc((void **)&d_a, N * sizeof(float));

    float *out = (float*)malloc((GridSize) * sizeof(float));
    float *d_out;
    cudaMalloc((void **)&d_out, (GridSize) * sizeof(float));

    for(int i = 0; i < N; i++){
        a[i] = 1.0f;
    }

    float groudtruth = N * 1.0f;

    cudaMemcpy(d_a, a, N * sizeof(float), cudaMemcpyHostToDevice);

    dim3 Grid(GridSize);
    dim3 Block(blockSize);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    reduce_warp_level<blockSize><<<Grid,Block>>>(d_a, d_out, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&milliseconds, start, stop);

    cudaMemcpy(out, d_out, GridSize * sizeof(float), cudaMemcpyDeviceToHost);
    printf("allcated %d blocks, data counts are %d \n", GridSize, N);
    bool is_right = CheckResult(out, groudtruth, GridSize);
    if(is_right) {
        printf("the ans is right\n");
    } else {
        printf("the ans is wrong\n");
        // for(int i = 0; i < GridSize;i++){
        //     printf("resPerBlock : %lf ",out[i]);
        // }
        // printf("\n");
        printf("groudtruth is: %f \n", groudtruth);
    }
    printf("reduce_warp_level latency = %f ms\n", milliseconds);

    cudaFree(d_a);
    cudaFree(d_out);
    free(a);
    free(out);
}
