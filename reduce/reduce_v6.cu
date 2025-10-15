#include <stdio.h>
#include <bits/stdc++.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define THREAD_PER_BLOCK 256

template <int blocksize>
__device__ void BlockSharedMemReduce(float* smem){
    if(blocksize >= 1024){
        if(threadIdx.x < 512){
            smem[threadIdx.x] += smem[threadIdx.x + 512];
        }
        __syncthreads();
    }
    if(blocksize >= 512){
        if(threadIdx.x < 256){
            smem[threadIdx.x] += smem[threadIdx.x + 256];
        }
        __syncthreads();
    }
    if(blocksize >= 256){
        if(threadIdx.x < 128){
            smem[threadIdx.x] += smem[threadIdx.x + 128];
        }
        __syncthreads();
    }
    if(blocksize >= 128){
        if(threadIdx.x < 64){
            smem[threadIdx.x] += smem[threadIdx.x + 64];
        }
        __syncthreads();
    }
    // final warp 
    if(threadIdx.x < 32){
        volatile float* vshm = smem;
        if(blocksize >= 64){
            vshm[threadIdx.x] += vshm[threadIdx.x + 32];
        }
        vshm[threadIdx.x] += vshm[threadIdx.x+ 16];
        vshm[threadIdx.x] += vshm[threadIdx.x+ 8];
        vshm[threadIdx.x] += vshm[threadIdx.x+ 4];
        vshm[threadIdx.x] += vshm[threadIdx.x+ 2];
        vshm[threadIdx.x] += vshm[threadIdx.x+ 1];
    }
}

// reduce_v6 for 循环完全展开
// latency: reduce_v6 latency = 1.691712 ms
template<int blockSize>
__global__ void reduce_v6(float *d_in, float *d_out, int nums){
    __shared__ float smem[THREAD_PER_BLOCK];

    unsigned int tid = threadIdx.x;
    /*
    泛指当前thread 在所有block 中的全局id, *2 代表当前block 要处理 *2 blocksize 的数据
    */
    unsigned int gtid = blockIdx.x * blockDim.x  + threadIdx.x;
    unsigned int total_thread_num = gridDim.x * blockDim.x;
    
    // 不再显式的指定一个线程处理两个元素，而是通过下列for循环来自动确定每个线程需要处理的元素个数
    float sum =0.f;
    for(int32_t i= gtid; i < nums; i+= total_thread_num){
        sum += d_in[i];
    }
    smem[tid] = sum;
    __syncthreads();
    // compute: reduce sum in share memory
    BlockSharedMemReduce<blockSize>(smem);

    if(tid == 0){
        d_out[blockIdx.x] = smem[0];
    }
    
}

// bool 
bool CheckResult(float *out, float groudtruth, int n){
    if (*out != groudtruth){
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
    // printf("device max gridsize: %d\n", deviceProp.maxGridSize[0]);
    // 向上进1
    int GridSize = std::min((N +256 -1) / 256, deviceProp.maxGridSize[0]);
    
    float* a = (float*) malloc(N * sizeof(float));
    float* d_a;
    
    cudaMalloc((void**)&d_a, N * sizeof(float));

    float *out = (float *) malloc(1 * sizeof(float));
    float *d_out;
    float *part_out;
    cudaMalloc((void**)&part_out, GridSize * sizeof(float));
    cudaMalloc((void**)&d_out, 1 * sizeof(float));

    for(int i=0; i<N; ++i){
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
    /*kernel launch*/
    reduce_v6<blockSize><<<Grid, Block>>>(d_a, part_out, N);
    reduce_v6<blockSize><<<1, Block>>>(part_out, d_out, GridSize);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&milliseconds, start, stop);

    cudaMemcpy(out, d_out, 1 * sizeof(float), cudaMemcpyDeviceToHost);
    printf("allcated %d blocks, data counts are %d\n", GridSize, N);
    bool is_right = CheckResult(out, groudtruth, GridSize);
    if(is_right) {
        printf("the ans is right\n");
    } else {
        printf("the ans is wrong\n");
        // for(int i = 0; i < GridSize;i++){
        //     printf("res per block : %lf ",out[i]);
        // }
        // printf("\n");
        printf("groudtruth is: %f \n", groudtruth);
    }
    printf("reduce_v6 latency = %f ms\n", milliseconds);
    cudaFree(d_a);
    cudaFree(d_out);
    free(a);
    free(out);
}