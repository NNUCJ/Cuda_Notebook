<!--
 * Copyrights (c) 2022 PAUL.CHENG(https://github.com/NNUCJ). All Rights Reserved
 * @Author: Paul.Cheng
 * @Date: 2025-09-12 09:23:27
 * @LastEditTime: 2025-09-16 23:57:35
 * @FilePath: /CUDA_Code/softmax/softmax.md
 * @Description:   
-->
# SoftMax Kernel 实现

&emsp;&emsp;softmax 计算防止计算溢出的计算公式如下
$$Softmax(z_{i})=\frac{exp(z_{i})}{\sum_jexp(z{j})}$$

## warp级别的Softmax

- 实现要点
1. `Vector local reduce` : 在读取向量的过程，即进行比较例如求出读取过程的最大值
2. `Thread local reduce`: 一个thead 进行向量化读取数据时候可以读取一个或者多个vector, 因此可以比较得到多个vector中的最大值
3. `Warp local reduce`: 多个thread 进行比较，只是此处可以使用warp shuffle 指令
4. 定义好一个thread 的寄存器用量


### Warp_softmax 实现 

&emsp;&emsp;"softmax/warp_softmax.cu"示例代码中，构建一个$1000 \times 1024$ 大小的tensor，在该kernel 实现并行方案中一个`warp`处理矩阵的一行，`grid`定义为`dim3 Grid(1, 125)`, `block`定义为`dim3 Block(32, 8)`, 从block的分配可以看出 x 方向分配了32个线程，即一个warp, y轴方向一共8个thread, Grid是一个1维的，在Y轴方向一共125 个block, 每个block 在Y方向包含8个线程，$125 \times 8 =1000$, 正好是矩阵的1000行。
<p align="center">
  <figure>
    <picture>
      <img src="./images/warp_softmax_grid划分.drawio.png" width="90%">
    </picture>
    <figcaption style="text-align: center; font-style: italic; margin-top: 8px;">
      图.warp_reduce grid与block划分示意
    </figcaption>
  </figure>
</p>


&emsp;&emsp;