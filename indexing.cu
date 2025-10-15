#include <stdio.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void sum(float *x){
    // 当前block在所有block 中的id
    int block_id = blockIdx.x;
    // 当前线程在其所在block 内的id
    int local_tid = threadIdx.x;
    // 当前线程在全局中的id
    int global_tid = block_id * blockDim.x + local_tid;
    printf("current block=%d, thread id in current block =%d, global thread id=%d\n", block_id, local_tid, global_tid);
    x[global_tid] += 1;
}

int main(){
    int N = 32;
    int nbytes = N * sizeof(float);
    float *dx, *hx;
    // allocate device mem
    cudaMalloc((void**) &dx, nbytes);

    // allocate cpu mem
    hx = (float*) malloc(nbytes);
    // init host data
    printf("hx, origin: \n");
    for(int i=0; i<N; i++){
        hx[i] = i;
        printf("%g\t", hx[i]);
    }
    printf("\n");
    //copy data for host to device
    cudaMemcpy(dx, hx, nbytes, cudaMemcpyHostToDevice);
    
    //launch cuda kernel 
    sum<<<1, N>>>(dx);
    // copy data from device to gpu
    cudaMemcpy(hx, dx, nbytes, cudaMemcpyDeviceToHost);
    printf("hx, current: \n");
    for(int i=0; i<N; i++){
        printf("%g\t", hx[i]);
    }
    printf("\n");
    cudaFree(dx);
    free(hx);
    return 0;
}