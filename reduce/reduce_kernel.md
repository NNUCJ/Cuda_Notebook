<!--
 * Copyrights (c) 2022 PAUL.CHENG(https://github.com/NNUCJ). All Rights Reserved
 * @Author: Paul.Cheng
 * @Date: 2025-09-04 22:44:12
 * @LastEditTime: 2025-09-10 11:36:58
 * @FilePath: /CUDA_Code/reduce/reduce_kernel.md
 * @Description:  
-->
# CUDA Reduce Kernel

## Two_pass 启动两次kernel 

1. Baseline : 一个线程做reduce


## Reduce v2 

&emsp;&emsp;消除bank conflict 

&emsp;&emsp;共享内存由多个Bank组成，每个Bank能够独立地为一个线程提供访问， 每个bank 的大小为4bytes。如果多个线程同时访问一个Bank内的不同的地址(有时也被称为同一个bank的不同字段)，便会发生冲突，导致访问请求被序列化，性能下降。

<p align="center">
  <figure>
    <picture>
      <img src="./images/bank_conflict.png" width="90%">
    </picture>
    <figcaption style="text-align: center; font-style: italic; margin-top: 8px;">
      图. bank 划分示意
    </figcaption>
  </figure>
</p>

&emsp;&emsp;如上图所示share memory 中按照32 个banck进行划分示意，同一个bank的不同字段即为bank[0][0], bank[1][0], bank[2][0],...,bank[n][0]。正常情况一个warp 32个线程，每个线程访问一个bank 那么可以达到最大的吞吐，但是如果多个线程访问同一个shared mem的地址被映射到同一个bank上，请求就变成了串行，性能自然就下降了。

&emsp;&emsp;如下代码块所示reduce_sum中存在的`bank conflict`:

```c++{.line-numbers}
    for(unsigned int s=1; s< blockDim.x; s *= 2){
        int index = 2 * s *tid;
        if(index < blockDim.x){
            smem[tid] += smem[index + s];
        }
        __syncthreads();
    }
```
&emsp;&emsp;如上代码代码块所示，只考虑reduce 的第一个迭代过程中0号warp， 把thread id 代入上述代码块:
- `thread 0`访问smem[0]、smem[1] 
- `thread 1`访问smem[2]、smem[3]
- .....
- `thread 16`访问smem[32]、smem[33]
- `thread 17`访问smem[34]、smem[35]
&emsp;&emsp;代码中数据类型为float, 正好4个字节，按照smem 的bank划分此时16-31号线程的将会访问bank示意图中的第二行，故0-15 thread分别和16-31号thread 发生bank conflict。


### reduce 中消除bank conflict

&emsp;&emsp;`reduce`算子中为了避免bank conflict出现，按照如下并行逻辑进行smem 数据处理。

```c++{.line-numbers}
    for(unsigned int index =blockDim.x / 2; index > 0; index >>= 1){
        if(tid < index){
            smem[tid] += smem[tid+index];
        }
        __syncthreads();
    }
```
&emsp;&emsp;假设一个block 中包含8个thread，如下图所示对0-7这8个数据进行求和，首先会通过`smem[tid] =  d_in[gtid];`将输入数据读入到对应block 的shared mem中。

<p align="center">
  <figure>
    <picture>
      <img src="./images/reduce_v2并行逻辑.png" width="70%">
    </picture>
    <figcaption style="text-align: center; font-style: italic; margin-top: 8px;">
      图. reduce v2并行逻辑
    </figcaption>
  </figure>
</p>

&emsp;&emsp;在示例中`blockDim.x = 8`表示一个block 中包含的线程数量。如代码块for循环所示，在第一次循环的时候，`index=4`， if判断条件中将只有一半的线程执行加法指令，在第一次循环中是前4个线程，thread 0 将执行smem[0]与smem[4]的加法（不再像之前的版本中是相邻的位置相加）。后续更新条件对`index`的值进行右移(即除2)， 具体示意如上图所示。

### 消除banck conflct 的常用方法

1. padding

&emsp;&emsp;Padding 的有点应用普遍，缺点仅适用于shared memory排布为二维的情况下，且浪费shared mem资源。

<p align="center">
  <figure>
    <picture>
      <img src="./images/padding策略.png" width="90%">
    </picture>
    <figcaption style="text-align: center; font-style: italic; margin-top: 8px;">
      图. padding策略
    </figcaption>
  </figure>
</p>

&emsp;&emsp;如上图红色框中所示一个warp 中每个thread 的bank 序号，在最初的状态下存在bank conflict, 改进做法中每列padding 4个元素，即可错开bank，实现每个thead 访问不同的bank。

2. Permute

&emsp;&emsp;使用乱序，目前多用于tensorcore GEMM中


## reduce v3 

&emsp;&emsp;reduce_v3 的优化思路让更多空闲的线程干活。




## reduce v4

&emsp;&emsp;展开for循环最后一个warp, 最后一轮迭代过程中，block 中只有warp0还在干活，此时无需syncthreads。`syncthreads`语句的开销很大，因为同步比较耗时。


## reduce v5

&emsp;&emsp;完全展开for循环省掉for循环中的判断和加法指令


## reduce v6


## warp level reduce

<p align="center">
  <figure>
    <picture>
      <img src="./images/warp_level.png" width="90%">
    </picture>
    <figcaption style="text-align: center; font-style: italic; margin-top: 8px;">
      图. warp 编程有哪些特性
    </figcaption>
  </figure>
</p>

&emsp;&emsp;如上图所示，在之前的reduce kernel 都是在thead block 上利用share memory 进行并行， 如果在warp 层面进行编程有什么优势。
1. 不需要考虑 warp divergence 
2. 线程上同步相对与block 层面使用share memory 时调用 `__syncthreads` 的开销要小得多。
3. warp 层面做数据的通信有更高的带宽。

### warp level primitive

&emsp;&emsp;warp 内各thread 间的寄存器可以相互访问。之前，warp 内各thread 只能通过share memory 来访问彼此的寄存器。

- `T __shfl_down_sync(unsigned mask, T var, unsigned int delta, int width=warpSize)`

&emsp;&emsp;表示mask选中得thread, 返回向后偏移delta 距离得thread的var(哪个寄存器)值。例如`__shfl_down_sync(0xffffffff, x, 2)`， 表示`laneid`为0~29的线程分别获得laneid 为2 ~ 31的线程中变量x的值。

<p align="center">
  <figure>
    <picture>
      <img src="./images/shul_down示例.drawio.png" width="90%">
    </picture>
    <figcaption style="text-align: center; font-style: italic; margin-top: 8px;">
      图. shfl_wodn_sync结果示例
    </figcaption>
  </figure>
</p>

&emsp;&emsp;需要注意的是上图中方框内的数值表示的是寄存器的值，而非thread id。

- `__shfl_up_sync`

&emsp;&emsp;与上述`__shfl_down_sync`的效果相反，mask 选中的threads 返回向前偏移deleta 距离的thread 的var的值。


