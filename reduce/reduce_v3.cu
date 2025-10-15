#include <stdio.h>
#include <bits/stdc++.h>
#include <cuda.h>
#include <cuda_runtime.h>

// reduce v3 让空闲线程干活
// latency: reduce_v3 latency = 1.752960 ms
template<int blockSize>
__global__ void reduce_v3(float *d_in, float *d_out){
    __shared__ float smem[blockSize];

    unsigned int tid = threadIdx.x;
    /*
    泛指当前thread 在所有block 中的全局id, *2 代表当前block 要处理 *2 blocksize 的数据
    */
    unsigned int gtid = blockIdx.x * (blockSize * 2) + threadIdx.x;
    // 每个线程加载两个元素到shared mem对应的位置
    smem[tid] = d_in[gtid] + d_in[gtid + blockSize];
    __syncthreads();

    for(unsigned int index = blockDim.x/2; index > 0; index >>= 1){
        if(tid < index){
            smem[tid] += smem[tid + index];
        }
        __syncthreads();
    }

    if(tid == 0){
        d_out[blockIdx.x] = smem[0];
    }
    
}

// bool 
bool CheckResult(float *out, float groudtruth, int n){
    float res = 0;
    for(int i=0; i<n; i++){
        res += out[i];
    }
    if(res != groudtruth){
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

    float *out = (float *) malloc(GridSize * sizeof(float));
    float *d_out;
    cudaMalloc((void**)&d_out, GridSize * sizeof(float));

    for(int i=0; i<N; ++i){
        a[i] = 1.0f;
    }

    float groudtruth = N * 1.0f;
    cudaMemcpy(d_a, a, N * sizeof(float), cudaMemcpyHostToDevice);
    
    dim3 Grid(GridSize);
    dim3 Block(blockSize/2);
    
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    /*kernel launch*/
    reduce_v3<blockSize/2><<<Grid, Block>>>(d_a, d_out);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&milliseconds, start, stop);

    cudaMemcpy(out, d_out, GridSize * sizeof(float), cudaMemcpyDeviceToHost);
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
    printf("reduce_v3 latency = %f ms\n", milliseconds);
    cudaFree(d_a);
    cudaFree(d_out);
    free(a);
    free(out);
}