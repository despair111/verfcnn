#include "sumcheck_prover.cuh"


template<typename FieldT> 
sumcheck_prover<FieldT>::sumcheck_prover(size_t logn, size_t u){
    this->logn = logn;
    this->u = u;
    this->n = 1 << logn;
    this->idx = 0;

    new (&(this->V)) libstl::vector<FieldT>(this->n);
    new (&(this->B)) libstl::vector<FieldT>(this->n);

    new (&(this->data0)) libstl::vector<FieldT>(this->n);
    new (&(this->data1)) libstl::vector<FieldT>(this->n);
    new (&(this->data2)) libstl::vector<FieldT>(this->n);

    cudaMalloc((void**)&res, 3 * sizeof(FieldT));

}


/*  -----------------------------------------------------------      */



template<typename FieldT> 
void sumcheck_prover<FieldT>::read_VB(libstl::vector<FieldT> V, libstl::vector<FieldT> B, size_t num){
    // size_t total_num = this->n;
    size_t total_num = num;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    gpu_read_data<<<block_num, thread_num>>>(this->V.gv, V.gv);
    gpu_read_data<<<block_num, thread_num>>>(this->B.gv, B.gv);
    // test1_1<<<1,1>>>(this->V.gv);
    // test1_1<<<1,1>>>(this->B.gv);
}


/*  -----------------------------------------------------------      */

template<typename FieldT> 
__device__ void cal_block_sum(libstl::vector<FieldT>* data, FieldT *smem, size_t num){
    size_t tid = threadIdx.x;
    size_t bid = blockIdx.x;
    for (int s=num/2; s>0; s>>=1) {
        if (tid < s) {
            smem[tid] = smem[tid] + smem[tid + s];
        }
        __syncthreads();
    }
    if(tid == 0){
        (*data)[bid] = smem[0];
    }
}


template<typename FieldT> 
__global__ void gpu_cal_poly(libstl::vector<FieldT>* V, libstl::vector<FieldT>* B, libstl::vector<FieldT>* data0, libstl::vector<FieldT>* data1, libstl::vector<FieldT>* data2, FieldT *rv, size_t total_num, size_t num){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t tid = threadIdx.x;
    size_t bid = blockIdx.x;
    size_t offset = total_num;
    // const size_t BLOCK_SIZE = blockDim.x;
    const size_t BLOCK_SIZE = 128;

    size_t WARP_SIZE = 32;

    FieldT v0 = (*V)[idx];
    FieldT v1 = (*V)[idx + offset];

    FieldT b0 = (*B)[idx];
    FieldT b1 = (*B)[idx + offset];

    FieldT r = rv[0];

    (*V)[idx] = v0 + (v1-v0)*r;
    (*B)[idx] = b0 + (b1-b0)*r;
    // if(idx == 1){
    //     printf("%lu\n", b0);
    // }

    FieldT x0 = v0 * b0;
    FieldT x1 = v1 * b1;
    FieldT x2 = (v1 + v1 - v0) * (b1 + b1 - b0);
    // printf("%lu\n", x1);

    // shuffle版本（不支持该类型，可以尝试拆分解决）
    // extern __shared__ FieldT smem[];
    // size_t blks = blockDim.x;
    // size_t flag = 0;
    // size_t s = 0;
    // while(blks > 0){
    //     if(tid >= blks){
    //         break;
    //     }
    //     if(flag == 1){
    //         x0 = smem[tid];
    //         __syncthreads();
    //     }
    //     if(blks >= WARP_SIZE){
    //         s = WARP_SIZE;
    //     }else{
    //         s = blks;
    //     }
    //     for(int offset = s >> 1;offset > 0;offset >>= 1){
    //         x0 += __shfl_down_sync(0xFFFFFFFF, x0, offset);
    //     }
    //     if(tid % 32 == 0){
    //         smem[tid/32] = x0;
    //     }
    //     __syncthreads();
    //     flag = 1;
    //     blks /= WARP_SIZE;
    // }
    // (*data)[bid] = smem[0];

    __shared__ FieldT smem[BLOCK_SIZE];
    // size_t num = BLOCK_SIZE;
    smem[tid] = x0;
    __syncthreads();
    cal_block_sum(data0, smem, num);
    __syncthreads();

    smem[tid] = x1;
    __syncthreads();
    cal_block_sum(data1, smem, num);
    __syncthreads();
    // if(idx == 0){
    //     printf("%lu\n", (*data0)[0]);
    //     printf("%lu\n", (*data1)[0]);
    // }

    smem[tid] = x2;
    __syncthreads();
    cal_block_sum(data2, smem, num);
    __syncthreads();
    
}


template<typename FieldT> 
__global__ void gpu_cal_sum(libstl::vector<FieldT>* data0, libstl::vector<FieldT>* data1, libstl::vector<FieldT>* data2, size_t num){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t tid = threadIdx.x;
    // const size_t BLOCK_SIZE = blockDim.x;
    const size_t BLOCK_SIZE = 128;
    __shared__ FieldT smem[BLOCK_SIZE];
    // size_t num = BLOCK_SIZE;
    smem[tid] = (*data0)[idx];
    __syncthreads();
    cal_block_sum(data0, smem, num);
    __syncthreads();

    smem[tid] = (*data1)[idx];
    __syncthreads();
    cal_block_sum(data1, smem, num);
    __syncthreads();

    smem[tid] = (*data2)[idx];
    __syncthreads();
    cal_block_sum(data2, smem, num);
    __syncthreads();

}

template<typename FieldT> 
__global__ void gpu_res(FieldT* res, libstl::vector<FieldT>* data0, libstl::vector<FieldT>* data1, libstl::vector<FieldT>* data2){
    res[0] = (*data0)[0];
    res[1] = (*data1)[0];
    res[2] = (*data2)[0];
}


template<typename FieldT> 
FieldT * sumcheck_prover<FieldT>::cal_poly(FieldT *rv, size_t num_n){
    // size_t total_n = this->logn - this->idx;
    size_t total_n = num_n;
    size_t total_num = 1 << (total_n - 1);
    size_t thread_num = 1 << 7;
    size_t block_num = total_num / thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }

    gpu_cal_poly<<<block_num, thread_num>>>(this->V.gv, this->B.gv, this->data0.gv, this->data1.gv, this->data2.gv, rv, total_num, thread_num);

    for(int i=total_n-1-7;i>0;i-=7){
        // printf("1111\n");
        total_num = 1 << i;
        thread_num = 1 << 7;
        block_num = total_num / thread_num;
        if(block_num == 0){
            block_num = 1;
            thread_num = total_num;
        }
        gpu_cal_sum<<<block_num, thread_num>>>(this->data0.gv, this->data1.gv, this->data2.gv, thread_num);
    }
    gpu_res<<<1,1>>>(this->res, this->data0.gv, this->data1.gv, this->data2.gv);
    // test0<<<1,1>>>(this->res);
    this->idx += 1;

    // test3<<<1,1>>>(this->data0.gv, this->data1.gv);
    // test1<<<1,1>>>(this->data0.gv);
    // test1<<<1,1>>>(this->data1.gv);
    
    // if(this->idx == this->logn){
    //     test4<<<1,1>>>(this->V.gv, this->B.gv);
    // }

    return this->res;

}


/*  --------------------------优化之后的---------------------------------      */

// template<typename FieldT> 
// __global__ void gpu_cal_poly_2(libstl::vector<FieldT>* V, libstl::vector<FieldT>* B, libstl::vector<FieldT>* data0, libstl::vector<FieldT>* data1, libstl::vector<FieldT>* data2, FieldT *rv, size_t total_num, size_t num){
//     size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
//     size_t tid = threadIdx.x;
//     size_t bid = blockIdx.x;
//     size_t offset = total_num;
//     const size_t BLOCK_SIZE = 128;

//     size_t WARP_SIZE = 32;

//     FieldT v0_0 = (*V)[idx];
//     FieldT v0_1 = (*V)[idx + offset];
//     FieldT v1_0 = (*V)[idx + offset + offset];
//     FieldT v1_1 = (*V)[idx + offset + offset + offset];

//     FieldT b0_0 = (*B)[idx];
//     FieldT b0_1 = (*B)[idx + offset];
//     FieldT b1_0 = (*B)[idx + offset + offset];
//     FieldT b1_1 = (*B)[idx + offset + offset + offset];

//     FieldT r = rv[0];

//     (*V)[idx] = v0_0 + (v1_0-v0_0)*r;
//     (*V)[idx + offset] = v0_1 + (v1_1-v0_1)*r;
//     (*B)[idx] = b0_0 + (b1_0-b0_0)*r;
//     (*B)[idx + offset] = b0_1 + (b1_1-b0_1)*r;

//     FieldT x0 = v0_0 * b0_0 + v0_1 * b0_1;
//     FieldT x1 = v1_0 * b1_0 + v1_1 * b1_1;
//     FieldT x2 = (v1_0 + v1_0 - v0_0) * (b1_0 + b1_0 - b0_0) + (v1_1 + v1_1 - v0_1) * (b1_1 + b1_1 - b0_1);


//     __shared__ FieldT smem[BLOCK_SIZE];
//     // size_t num = BLOCK_SIZE;
//     smem[tid] = x0;
//     __syncthreads();
//     cal_block_sum(data0, smem, num);
//     __syncthreads();

//     smem[tid] = x1;
//     __syncthreads();
//     cal_block_sum(data1, smem, num);
//     __syncthreads();

//     smem[tid] = x2;
//     __syncthreads();
//     cal_block_sum(data2, smem, num);
//     __syncthreads();
    
// }

// template<typename FieldT> 
// __global__ void gpu_cal_sum_2(libstl::vector<FieldT>* data0, libstl::vector<FieldT>* data1, libstl::vector<FieldT>* data2, size_t total_num, size_t num){
//     size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
//     size_t tid = threadIdx.x;
//     // const size_t BLOCK_SIZE = blockDim.x;
//     size_t offset = total_num;
//     const size_t BLOCK_SIZE = 128;
//     __shared__ FieldT smem[BLOCK_SIZE];
//     // size_t num = BLOCK_SIZE;
//     smem[tid] = (*data0)[idx] + (*data0)[idx + offset];
//     __syncthreads();
//     cal_block_sum(data0, smem, num);
//     __syncthreads();

//     smem[tid] = (*data1)[idx] + (*data1)[idx + offset];
//     __syncthreads();
//     cal_block_sum(data1, smem, num);
//     __syncthreads();

//     smem[tid] = (*data2)[idx] + (*data2)[idx + offset];
//     __syncthreads();
//     cal_block_sum(data2, smem, num);
//     __syncthreads();

// }


// template<typename FieldT> 
// FieldT * sumcheck_prover<FieldT>::cal_poly(FieldT *rv, size_t num_n){
//     // int total_n = this->logn - this->idx;
//     int total_n = num_n;
//     size_t total_num = 0;
//     size_t thread_num = 0;
//     size_t block_num = 0;
//     size_t flag = 0;
//     if(total_n - 2 >= 0){
//         total_num = 1 << (total_n - 2);
//         thread_num = 1 << 7;
//         block_num = total_num / thread_num;
//         if(block_num == 0){
//             block_num = 1;
//             thread_num = total_num;
//         }
//         gpu_cal_poly_2<<<block_num, thread_num>>>(this->V.gv, this->B.gv, this->data0.gv, this->data1.gv, this->data2.gv, rv, total_num, thread_num);
//         flag = 1;
//     }else{
//         total_num = 1 << (total_n - 1);
//         thread_num = 1 << 7;
//         block_num = total_num / thread_num;
//         if(block_num == 0){
//             block_num = 1;
//             thread_num = total_num;
//         }
//         gpu_cal_poly<<<block_num, thread_num>>>(this->V.gv, this->B.gv, this->data0.gv, this->data1.gv, this->data2.gv, rv, total_num, thread_num);
//     }


//     for(int i=total_n-1-7-flag;i>0;i-=7){
//         if(i-1>=0){
//             i -= 1;
//             total_num = 1 << i;
//             thread_num = 1 << 7;
//             block_num = total_num / thread_num;
//             if(block_num == 0){
//                 block_num = 1;
//                 thread_num = total_num;
//             }
//             gpu_cal_sum_2<<<block_num, thread_num>>>(this->data0.gv, this->data1.gv, this->data2.gv, total_num, thread_num);
//         }else{
//             total_num = 1 << i;
//             thread_num = 1 << 7;
//             block_num = total_num / thread_num;
//             if(block_num == 0){
//                 block_num = 1;
//                 thread_num = total_num;
//             }
//             gpu_cal_sum<<<block_num, thread_num>>>(this->data0.gv, this->data1.gv, this->data2.gv, thread_num);
//         }
//     }
//     gpu_res<<<1,1>>>(this->res, this->data0.gv, this->data1.gv, this->data2.gv);

//     this->idx += 1;

//     // if(this->idx == this->logn){
//     //     test4<<<1,1>>>(this->V.gv, this->B.gv);
//     // }

//     return this->res;

// }








/*  -----------------------------------------------------------      */



template<typename FieldT> 
void sumcheck_prover<FieldT>::free(){
    V.free();
    B.free();
    data0.free();
    data1.free();
    data2.free();

    cudaFree(res);
    res = nullptr;
}


/*  -----------------------------------------------------------      */

/*                             一维sumcheck                          */

/*  -----------------------------------------------------------      */


template<typename FieldT> 
sumcheck_prover_one<FieldT>::sumcheck_prover_one(size_t logn){
    this->logn = logn;
    n = 1 << logn;

    new (&(this->data)) libstl::vector<FieldT>(this->n);

    new (&(this->data0)) libstl::vector<FieldT>(this->n);
    new (&(this->data1)) libstl::vector<FieldT>(this->n);

    cudaMalloc((void**)&res, 2 * sizeof(FieldT));

    this->idx = 0;

}



/*  -----------------------------------------------------------      */


template<typename FieldT> 
void sumcheck_prover_one<FieldT>::read_V(libstl::vector<FieldT> V, size_t num){
    size_t total_num = num;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    gpu_read_data<<<block_num, thread_num>>>(this->data.gv, V.gv);
}


/*  -----------------------------------------------------------      */

template<typename FieldT> 
__global__ void gpu_cal_poly_one(libstl::vector<FieldT>* V, libstl::vector<FieldT>* data0, libstl::vector<FieldT>* data1, FieldT *rv, size_t total_num, size_t num){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t tid = threadIdx.x;
    size_t bid = blockIdx.x;
    size_t offset = total_num;
    const size_t BLOCK_SIZE = 128;

    size_t WARP_SIZE = 32;

    FieldT v0 = (*V)[idx];
    FieldT v1 = (*V)[idx + offset];

    FieldT r = rv[0];

    (*V)[idx] = v0 + (v1-v0)*r;

    FieldT x0 = v0;
    FieldT x1 = v1;


    __shared__ FieldT smem[BLOCK_SIZE];
    smem[tid] = x0;
    __syncthreads();
    cal_block_sum(data0, smem, num);
    __syncthreads();

    smem[tid] = x1;
    __syncthreads();
    cal_block_sum(data1, smem, num);
    __syncthreads();

    
}


template<typename FieldT> 
__global__ void gpu_cal_sum_one(libstl::vector<FieldT>* data0, libstl::vector<FieldT>* data1, size_t num){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t tid = threadIdx.x;
    const size_t BLOCK_SIZE = 128;
    __shared__ FieldT smem[BLOCK_SIZE];
    // size_t num = BLOCK_SIZE;
    smem[tid] = (*data0)[idx];
    __syncthreads();
    cal_block_sum(data0, smem, num);
    __syncthreads();

    smem[tid] = (*data1)[idx];
    __syncthreads();
    cal_block_sum(data1, smem, num);
    __syncthreads();

}

template<typename FieldT> 
__global__ void gpu_res_one(FieldT* res, libstl::vector<FieldT>* data0, libstl::vector<FieldT>* data1){
    res[0] = (*data0)[0];
    res[1] = (*data1)[0];
}


template<typename FieldT> 
FieldT * sumcheck_prover_one<FieldT>::cal_poly(FieldT *rv, size_t num_n){
    size_t total_n = num_n;
    size_t total_num = 1 << (total_n - 1);
    size_t thread_num = 1 << 7;
    size_t block_num = total_num / thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    gpu_cal_poly_one<<<block_num, thread_num>>>(this->data.gv, this->data0.gv, this->data1.gv, rv, total_num, thread_num);

    for(int i=total_n-1-7;i>0;i-=7){
        total_num = 1 << i;
        thread_num = 1 << 7;
        block_num = total_num / thread_num;
        if(block_num == 0){
            block_num = 1;
            thread_num = total_num;
        }
        gpu_cal_sum_one<<<block_num, thread_num>>>(this->data0.gv, this->data1.gv, thread_num);
    }
    gpu_res_one<<<1,1>>>(this->res, this->data0.gv, this->data1.gv);
    this->idx += 1;


    return this->res;

}

/*  -----------------------------------------------------------      */


template<typename FieldT> 
void sumcheck_prover_one<FieldT>::free(){
    data.free();
    data0.free();
    data1.free();
    cudaFree(res);
    res = nullptr;
}


/*  -----------------------------------------------------------      */
