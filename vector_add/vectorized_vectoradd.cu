#include <stdio.h>
#include <cuda.h>
#include <cuda_runtime.h>


#define ARRAY_SIZE 100000000   //Array size has to exceed L2 size to avoid L2 cache residence
#define MEMORY_OFFSET 10000000
#define BENCH_ITER 10
#define THREADS_NUM 256

// float4 vectoradd
__global__ void mem_bw(float* A, float* B, float* C){
    // 泛指当前线程所在block范围内的全局id
    int idx = blockIdx.x * blockDim.x  + threadIdx.x;
    // 循环条件中，i+= blockDim.x * gridDim.x 表示分配的线程数量比数据量要小时，需要通过循环进行处理
    for(int i = idx; i < MEMORY_OFFSET / 4; i += blockDim.x * gridDim.x){
        float4 a1 = reinterpret_cast<float4*>(A)[i];
        float4 b1 = reinterpret_cast<float4*>(B)[i];
        float4 c1;
        c1.x = a1.x + b1.x;
        c1.y = a1.y + b1.y;
        c1.z = a1.z + b1.z;
        c1.w = a1.w + b1.w;
        reinterpret_cast<float4*>(C)[i] = c1;
    }
}

void vec_add_cpu(float *x, float *y, float *z, int N)
{
    for (int i = 0; i < 20; i++) z[i] = y[i] + x[i];
}


int main(){
    float *x = (float*) malloc(ARRAY_SIZE * sizeof(float));
    float *y = (float*) malloc(ARRAY_SIZE * sizeof(float));
    float *z = (float*) malloc(ARRAY_SIZE * sizeof(float));

    float *dx, *dy, *dz;
    // malloc gpu mem
    cudaMalloc((void**) &dx, ARRAY_SIZE * sizeof(float));
    cudaMalloc((void**) &dy, ARRAY_SIZE * sizeof(float));
    cudaMalloc((void**) &dz, ARRAY_SIZE * sizeof(float));

    float milliseconds = 0;
    
    //init cpu data
    for(int i=0; i<ARRAY_SIZE; i++){
        x[i] = (float)i;
        y[i] = (float)i;
    }

    // copy data from cpu to gpu
    cudaMemcpy(dx, x, ARRAY_SIZE*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dy, y, ARRAY_SIZE*sizeof(float), cudaMemcpyHostToDevice);

    int BlockNums = MEMORY_OFFSET / 256;
    
    //warm up to occupy L2 cache
    printf("warm up start\n");
    mem_bw<<<BlockNums / 4, THREADS_NUM>>>(dx, dy, dz);
    printf("warm up end\n");
    //time start using cudaEvent
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    for(int i=BENCH_ITER -1; i>=0; --i){
        mem_bw<<<BlockNums/4, THREADS_NUM>>>(dx + i * MEMORY_OFFSET, dy+i * MEMORY_OFFSET, dz + i * MEMORY_OFFSET);
    }
    // time stop using cudaEvent
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&milliseconds, start, stop);
    
    cudaMemcpy(z, dz, ARRAY_SIZE *sizeof(float), cudaMemcpyDeviceToHost);

    // cpu compute
    float* cpu_res = (float*) malloc(20 * sizeof(float));
    vec_add_cpu(x, y, cpu_res, ARRAY_SIZE);
    
    // check result
    for(int i=0; i< 20; i++){
        if(fabs(cpu_res[i] - z[i]) > 1e-6){
            printf("Result verification failed at element index %d!\n", i);
        }
    }
	printf("Result right\n");
	unsigned N = ARRAY_SIZE * 4;
	/* 测量显存带宽时, 根据实际读写的数组个数, 指定下行是 1*(float)N 还是 2*(float)N 还是 3*(float)N  */
	printf("Mem BW= %f (GB/sec)\n", 3 * (float)N / milliseconds / 1e6);
    /*3070ti 测试结果 Mem BW= 539.095232 (GB/sec) */
    cudaFree(dx);
    cudaFree(dy);
    cudaFree(dz);

    free(x);
  	free(y);
  	free(z);
    free(cpu_res);
}