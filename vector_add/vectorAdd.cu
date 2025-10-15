#include <stdio.h>
#include <cuda.h>
#include <cuda_runtime.h>

typedef float FLOAT;


__global__ void vector_add(FLOAT *x, FLOAT *y, FLOAT *z, int N){
    // 2D grid
    /*
    (blockIdx.x,blockIdx.y)表示当前block 在整个gird 中位置
    */
    int global_idx = ((blockIdx.x + blockIdx.y * gridDim.x) * blockDim.x)+threadIdx.x;
    if(global_idx < N) z[global_idx] = x[global_idx] + y[global_idx];
}

void vec_add_cpu(FLOAT *x, FLOAT *y, FLOAT *z, int N){
    for(int i=0; i< N; i++){
        z[i] = x[i] + y[i];
    }
}

int main(){
    int N = 10000;
    int nbytes =  N * sizeof(FLOAT);
    
    // 1D block
    int bs = 256;
    
    // 2D grid
    int s = ceil(sqrt((N + bs -1.) / bs));
    dim3 grid(s, s);

    FLOAT *dx, *hx;
    FLOAT *dy, *hy;
    FLOAT *dz, *hz;

    /*allocate gpu mem*/
    cudaMalloc((void**) &dx, nbytes);
    cudaMalloc((void**) &dy, nbytes);
    cudaMalloc((void**) &dz, nbytes);

    /*init time*/
    float milliseconds = 0.;
    
    hx = (FLOAT *) malloc(nbytes);
    hy = (FLOAT *) malloc(nbytes);
    hz = (FLOAT *) malloc(nbytes);
    /*init cpu data*/
    for(int i=0; i< N; i++){
        hx[i] = i;
        hy[i] = i;
    }

    // copy data from cpu to gpu
    cudaMemcpy(dx, hx, nbytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dy, hy, nbytes, cudaMemcpyHostToDevice);

    // event recore
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    /*launch GPU kernel*/
    vector_add<<<grid, bs>>>(dx, dy, dz, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&milliseconds, start, stop);
    
    /*copy GPU to host*/
    cudaMemcpy(hz, dz, nbytes, cudaMemcpyDeviceToHost);

    /*cup compute*/
    FLOAT* hz_cpu_res = (FLOAT *)malloc(nbytes);
    /* cpu logits*/
    vec_add_cpu(hx, hy, hz_cpu_res, N);

    for(int i=0; i<N; i++){
        if(fabs(hz_cpu_res[i] - hz[i] > 1e-6)){
            printf("Result verification failed at element index %d!\n", i);

        }
    }
    printf("Result right\n");
    cudaFree(dx);
    cudaFree(dy);
    cudaFree(dz);

    free(hx);
    free(hy);
    free(hz);
    free(hz_cpu_res);
    return 0;
}