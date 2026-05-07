#include "pipeline_sumcheck_prover.cuh"


/*  -----------------------------------------------------------      */


template<typename FieldT> 
pipeline_sumcheck_prover<FieldT>::pipeline_sumcheck_prover(size_t logn){
    this->logn = logn;
    this->n = 1 << logn;

    // new (&A) libstl::vector<scalar_t>(n);
    // new (&B) libstl::vector<scalar_t>(n);
    // new (&C) libstl::vector<scalar_t>(n);

    cudaMalloc((void**)&res, 4 * logn * sizeof(FieldT));

    A = (libstl::vector<FieldT> *)malloc(sizeof(libstl::vector<FieldT>) * 2);
    B = (libstl::vector<FieldT> *)malloc(sizeof(libstl::vector<FieldT>) * 2);
    C = (libstl::vector<FieldT> *)malloc(sizeof(libstl::vector<FieldT>) * 2);

    data0 = (libstl::vector<FieldT> *)malloc(sizeof(libstl::vector<FieldT>) * 2);
    data1 = (libstl::vector<FieldT> *)malloc(sizeof(libstl::vector<FieldT>) * 2);
    data2 = (libstl::vector<FieldT> *)malloc(sizeof(libstl::vector<FieldT>) * 2);
    data3 = (libstl::vector<FieldT> *)malloc(sizeof(libstl::vector<FieldT>) * 2);

    for(int i=0;i<2;i++){
        new (&(A[i])) libstl::vector<scalar_t>(2*n);
        new (&(B[i])) libstl::vector<scalar_t>(2*n);
        new (&(C[i])) libstl::vector<scalar_t>(2*n);
        new (&(data0[i])) libstl::vector<scalar_t>(n);
        new (&(data1[i])) libstl::vector<scalar_t>(n);
        new (&(data2[i])) libstl::vector<scalar_t>(n);
        new (&(data3[i])) libstl::vector<scalar_t>(n);
    }

    flag = 0;
    data_flag = 0;

}








/*  -----------------------------------------------------------      */

template<typename FieldT> 
__global__ void gpu_read_data_pipe_sumcheck(libstl::vector<FieldT> *src, libstl::vector<FieldT> *dst, size_t offset){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    (*dst)[idx + offset] = (*src)[idx];
}


template<typename FieldT> 
void pipeline_sumcheck_prover<FieldT>::read_data(libstl::vector<FieldT> src_A, size_t total_num){
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    gpu_read_data_pipe_sumcheck<<<block_num, thread_num>>>(src_A.gv, A[flag].gv, total_num);
}

template<typename FieldT> 
void pipeline_sumcheck_prover<FieldT>::read_data(libstl::vector<FieldT> src_A, libstl::vector<FieldT> src_B, size_t total_num){
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    gpu_read_data_pipe_sumcheck<<<block_num, thread_num>>>(src_A.gv, A[flag].gv, total_num);
    gpu_read_data_pipe_sumcheck<<<block_num, thread_num>>>(src_B.gv, B[flag].gv, total_num);
}

template<typename FieldT> 
void pipeline_sumcheck_prover<FieldT>::read_data(libstl::vector<FieldT> src_A, libstl::vector<FieldT> src_B, libstl::vector<FieldT> src_C, size_t total_num){
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    gpu_read_data_pipe_sumcheck<<<block_num, thread_num>>>(src_A.gv, A[flag].gv, total_num);
    gpu_read_data_pipe_sumcheck<<<block_num, thread_num>>>(src_B.gv, B[flag].gv, total_num);
    gpu_read_data_pipe_sumcheck<<<block_num, thread_num>>>(src_C.gv, C[flag].gv, total_num);
}



/*  -----------------------------------------------------------      */

template<typename FieldT> 
__device__ void cal_seg_sum(FieldT *data, size_t sum_num, libstl::vector<FieldT> *dst, size_t dst_idx){
    size_t tid = threadIdx.x;
    for(int i=sum_num >> 1;i>0;i>>=1){
        if(tid < i){
            data[tid] = data[tid] + data[tid + i];
        }
        __syncthreads();
    }
    if(tid == 0){
        (*dst)[dst_idx] = data[tid];
    }
}


template<typename FieldT> 
__device__ void cal_res_sum(FieldT *data, size_t offset, size_t sum_num, FieldT *res, size_t res_idx){
    size_t tid = threadIdx.x;
    size_t inner_idx = tid % sum_num;
    // printf("%d\n", (int)inner_idx);
    for(int i=sum_num >> 1;i>0;i>>=1){
        if(inner_idx < i){
            data[tid] = data[tid] + data[tid + i];
        }
        // __syncthreads();
    }
    if(inner_idx == 0){
        res[res_idx] = data[tid];
    }
}

/*  -----------------------------------------------------------      */

template<typename FieldT> 
__global__ void gpu_cal_poly(
    libstl::vector<FieldT> *A, libstl::vector<FieldT> *A_dst,
    libstl::vector<FieldT> *data0, libstl::vector<FieldT> *data1,
    FieldT *res, FieldT *rv,
    size_t num, size_t total_num, size_t max_level
){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t tid = threadIdx.x;
    if(idx < total_num){
        size_t level = 0;
        size_t tmp_idx = idx;
        size_t src_start = total_num;
        while(tmp_idx >= num && level <= max_level){
            level += 1;
            src_start >>= 1;
            tmp_idx %= num;
            num >>= 1;
        }
        if(level == max_level + 1){
            return ;
        }
        size_t front_idx = src_start + tmp_idx;
        size_t back_idx = src_start + tmp_idx + num;
        FieldT A0 = (*A)[front_idx];
        FieldT A1 = (*A)[back_idx];
        FieldT r = rv[level];
        size_t dst_idx = (src_start >> 1) + tmp_idx;
        (*A_dst)[dst_idx] = (A1-A0) * r + A0;

        FieldT x0 = A0;
        FieldT x1 = A1;

        __shared__ FieldT smem0[128];
        __shared__ FieldT smem1[128];
        smem0[tid] = x0;
        smem1[tid] = x1;
        __syncthreads();

        if(num > 128){
            size_t sum_num = 128;
            size_t save_num = num / 128;
            size_t dst_idx = save_num + tmp_idx/128;
            cal_seg_sum(smem0, sum_num, data0, dst_idx);
            cal_seg_sum(smem1, sum_num, data1, dst_idx);
        }else{
            size_t offset = num;
            size_t sum_num = num;
            size_t res_idx = level * 4 + 0;
            cal_res_sum(smem0, offset, sum_num, res, res_idx);
            res_idx = level * 4 + 1;
            cal_res_sum(smem1, offset, sum_num, res, res_idx);
        }

    }


    
}


template<typename FieldT> 
__global__ void gpu_cal_poly(
    libstl::vector<FieldT> *A, libstl::vector<FieldT> *A_dst,
    libstl::vector<FieldT> *B, libstl::vector<FieldT> *B_dst,
    libstl::vector<FieldT> *data0, libstl::vector<FieldT> *data1, libstl::vector<FieldT> *data2,
    FieldT *res, FieldT *rv,
    size_t num, size_t total_num, size_t max_level
){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t tid = threadIdx.x;
    if(idx < total_num){
        size_t level = 0;
        size_t tmp_idx = idx;
        size_t src_start = total_num;
        while(tmp_idx >= num && level <= max_level){
            level += 1;
            src_start >>= 1;
            tmp_idx %= num;
            num >>= 1;
        }
        if(level == max_level + 1){
            return ;
        }
        size_t front_idx = src_start + tmp_idx;
        size_t back_idx = src_start + tmp_idx + num;
        FieldT A0 = (*A)[front_idx];
        FieldT A1 = (*A)[back_idx];
        FieldT B0 = (*B)[front_idx];
        FieldT B1 = (*B)[back_idx];
        FieldT r = rv[level];
        size_t dst_idx = (src_start >> 1) + tmp_idx;
        (*A_dst)[dst_idx] = (A1-A0) * r + A0;
        (*B_dst)[dst_idx] = (B1-B0) * r + B0;

        FieldT x0 = A0 * B0;
        FieldT x1 = A1 * B1;
        FieldT x2 = (A1 + A1 - A0) * (B1 + B1 - B0);

        __shared__ FieldT smem0[128];
        __shared__ FieldT smem1[128];
        __shared__ FieldT smem2[128];
        smem0[tid] = x0;
        smem1[tid] = x1;
        smem2[tid] = x2;
        __syncthreads();

        if(num > 128){
            size_t sum_num = 128;
            size_t save_num = num / 128;
            size_t dst_idx = save_num + tmp_idx/128;
            cal_seg_sum(smem0, sum_num, data0, dst_idx);
            cal_seg_sum(smem1, sum_num, data1, dst_idx);
            cal_seg_sum(smem2, sum_num, data2, dst_idx);
        }else{
            size_t offset = num;
            size_t sum_num = num;
            size_t res_idx = level * 4 + 0;
            cal_res_sum(smem0, offset, sum_num, res, res_idx);
            res_idx = level * 4 + 1;
            cal_res_sum(smem1, offset, sum_num, res, res_idx);
            res_idx = level * 4 + 2;
            cal_res_sum(smem2, offset, sum_num, res, res_idx);
        }
        

    }
    
}


template<typename FieldT> 
__global__ void gpu_cal_poly(
    libstl::vector<FieldT> *A, libstl::vector<FieldT> *A_dst,
    libstl::vector<FieldT> *B, libstl::vector<FieldT> *B_dst,
    libstl::vector<FieldT> *C, libstl::vector<FieldT> *C_dst,
    libstl::vector<FieldT> *data0, libstl::vector<FieldT> *data1, libstl::vector<FieldT> *data2, libstl::vector<FieldT> *data3,
    FieldT *res, FieldT *rv,
    size_t num, size_t total_num, size_t max_level
){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t tid = threadIdx.x;
    if(idx < total_num){
        size_t level = 0;
        size_t tmp_idx = idx;
        size_t src_start = total_num;
        while(tmp_idx >= num && level <= max_level){
            level += 1;
            src_start >>= 1;
            tmp_idx %= num;
            num >>= 1;
        }
        if(level == max_level + 1){
            return ;
        }
        size_t front_idx = src_start + tmp_idx;
        size_t back_idx = src_start + tmp_idx + num;
        FieldT A0 = (*A)[front_idx];
        FieldT A1 = (*A)[back_idx];
        FieldT B0 = (*B)[front_idx];
        FieldT B1 = (*B)[back_idx];
        FieldT C0 = (*C)[front_idx];
        FieldT C1 = (*C)[back_idx];
        FieldT r = rv[level];
        size_t dst_idx = (src_start >> 1) + tmp_idx;
        (*A_dst)[dst_idx] = (A1-A0) * r + A0;
        (*B_dst)[dst_idx] = (B1-B0) * r + B0;

        FieldT x0 = A0 * B0 * C0;
        FieldT x1 = A1 * B1 * C1;
        FieldT x2 = (A1 + A1 - A0) * (B1 + B1 - B0) * (C1 + C1 - C0);
        FieldT x3 = (A0 + A0 - A1) * (B0 + B0 - B1) * (C0 + C0 - C1);

        __shared__ FieldT smem0[128];
        __shared__ FieldT smem1[128];
        __shared__ FieldT smem2[128];
        __shared__ FieldT smem3[128];
        smem0[tid] = x0;
        smem1[tid] = x1;
        smem2[tid] = x2;
        smem3[tid] = x3;
        __syncthreads();

        if(num > 128){
            size_t sum_num = 128;
            size_t save_num = num / 128;
            size_t dst_idx = save_num + tmp_idx/128;
            cal_seg_sum(smem0, sum_num, data0, dst_idx);
            cal_seg_sum(smem1, sum_num, data1, dst_idx);
            cal_seg_sum(smem2, sum_num, data2, dst_idx);
            cal_seg_sum(smem3, sum_num, data3, dst_idx);
        }else{
            size_t offset = num;
            size_t sum_num = num;
            size_t res_idx = level * 4 + 0;
            cal_res_sum(smem0, offset, sum_num, res, res_idx);
            res_idx = level * 4 + 1;
            cal_res_sum(smem1, offset, sum_num, res, res_idx);
            res_idx = level * 4 + 2;
            cal_res_sum(smem2, offset, sum_num, res, res_idx);
            res_idx = level * 4 + 3;
            cal_res_sum(smem3, offset, sum_num, res, res_idx);
        }
        
    }
    
}

/*  -----------------------------------------------------------      */


template<typename FieldT> 
__global__ void gpu_cal_res(
    FieldT *res, libstl::vector<FieldT> *data0, libstl::vector<FieldT> *data1,
    libstl::vector<FieldT> *dst_data0, libstl::vector<FieldT> *dst_data1,
    size_t num, size_t total_num, size_t max_level
){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t tid = threadIdx.x;
    if(idx < total_num){
        size_t level = 0;
        size_t tmp_idx = idx;
        size_t src_start = total_num;
        while(tmp_idx >= num && level <= max_level){
            level += 1;
            src_start >>= 1;
            tmp_idx %= num;
            num >>= 1;
        }
        if(level == max_level + 1){
            return ;
        }

        size_t src_idx = src_start + tmp_idx;

        __shared__ FieldT smem0[128];
        __shared__ FieldT smem1[128];
        smem0[tid] = (*data0)[src_idx];
        smem1[tid] = (*data1)[src_idx];
        __syncthreads();

        if(num > 128){
            size_t sum_num = 128;
            size_t save_num = num / 128;
            size_t dst_idx = save_num + tmp_idx/128;
            cal_seg_sum(smem0, sum_num, dst_data0, dst_idx);
            cal_seg_sum(smem1, sum_num, dst_data1, dst_idx);
        }else{
            size_t offset = num;
            size_t sum_num = num;
            size_t res_idx = level * 4 + 0;
            cal_res_sum(smem0, offset, sum_num, res, res_idx);
            res_idx = level * 4 + 1;
            cal_res_sum(smem1, offset, sum_num, res, res_idx);
        }
    }
}


template<typename FieldT> 
__global__ void gpu_cal_res(
    FieldT *res, libstl::vector<FieldT> *data0, libstl::vector<FieldT> *data1, libstl::vector<FieldT> *data2,
    libstl::vector<FieldT> *dst_data0, libstl::vector<FieldT> *dst_data1, libstl::vector<FieldT> *dst_data2,
    size_t num, size_t total_num, size_t max_level
){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t tid = threadIdx.x;
    if(idx < total_num){
        size_t level = 0;
        size_t tmp_idx = idx;
        size_t src_start = total_num;
        while(tmp_idx >= num && level <= max_level){
            level += 1;
            src_start >>= 1;
            tmp_idx %= num;
            num >>= 1;
        }
        if(level == max_level + 1){
            return ;
        }

        size_t src_idx = src_start + tmp_idx;

        __shared__ FieldT smem0[128];
        __shared__ FieldT smem1[128];
        __shared__ FieldT smem2[128];
        smem0[tid] = (*data0)[src_idx];
        smem1[tid] = (*data1)[src_idx];
        smem2[tid] = (*data2)[src_idx];
        __syncthreads();

        if(num > 128){
            size_t sum_num = 128;
            size_t save_num = num / 128;
            size_t dst_idx = save_num + tmp_idx/128;
            cal_seg_sum(smem0, sum_num, dst_data0, dst_idx);
            cal_seg_sum(smem1, sum_num, dst_data1, dst_idx);
            cal_seg_sum(smem2, sum_num, dst_data2, dst_idx);
        }else{
            size_t offset = num;
            size_t sum_num = num;
            size_t res_idx = level * 4 + 0;
            cal_res_sum(smem0, offset, sum_num, res, res_idx);
            res_idx = level * 4 + 1;
            cal_res_sum(smem1, offset, sum_num, res, res_idx);
            res_idx = level * 4 + 2;
            cal_res_sum(smem2, offset, sum_num, res, res_idx);
        }
    }
}

template<typename FieldT> 
__global__ void gpu_cal_res(
    FieldT *res, libstl::vector<FieldT> *data0, libstl::vector<FieldT> *data1, libstl::vector<FieldT> *data2, libstl::vector<FieldT> *data3,
    libstl::vector<FieldT> *dst_data0, libstl::vector<FieldT> *dst_data1, libstl::vector<FieldT> *dst_data2, libstl::vector<FieldT> *dst_data3,
    size_t num, size_t total_num, size_t max_level
){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t tid = threadIdx.x;
    if(idx < total_num){
        size_t level = 0;
        size_t tmp_idx = idx;
        size_t src_start = total_num;
        while(tmp_idx >= num && level <= max_level){
            level += 1;
            src_start >>= 1;
            tmp_idx %= num;
            num >>= 1;
        }
        if(level == max_level + 1){
            return ;
        }

        size_t src_idx = src_start + tmp_idx;

        __shared__ FieldT smem0[128];
        __shared__ FieldT smem1[128];
        __shared__ FieldT smem2[128];
        __shared__ FieldT smem3[128];
        smem0[tid] = (*data0)[src_idx];
        smem1[tid] = (*data1)[src_idx];
        smem2[tid] = (*data2)[src_idx];
        smem3[tid] = (*data3)[src_idx];
        __syncthreads();

        if(num > 128){
            size_t sum_num = 128;
            size_t save_num = num / 128;
            size_t dst_idx = save_num + tmp_idx/128;
            cal_seg_sum(smem0, sum_num, dst_data0, dst_idx);
            cal_seg_sum(smem1, sum_num, dst_data1, dst_idx);
            cal_seg_sum(smem2, sum_num, dst_data2, dst_idx);
            cal_seg_sum(smem3, sum_num, dst_data3, dst_idx);
        }else{
            size_t offset = num;
            size_t sum_num = num;
            size_t res_idx = level * 4 + 0;
            cal_res_sum(smem0, offset, sum_num, res, res_idx);
            res_idx = level * 4 + 1;
            cal_res_sum(smem1, offset, sum_num, res, res_idx);
            res_idx = level * 4 + 2;
            cal_res_sum(smem2, offset, sum_num, res, res_idx);
            res_idx = level * 4 + 3;
            cal_res_sum(smem3, offset, sum_num, res, res_idx);
        }
    }
}


template<typename FieldT> 
FieldT *pipeline_sumcheck_prover<FieldT>::cal_pipeline_poly(FieldT *one_rv, size_t type){
    size_t total_num = n;
    size_t thread_num = 128;
    size_t block_num = total_num / thread_num;
    if(total_num % thread_num != 0){
        block_num += 1;
    }
    size_t num = n >> 1;
    size_t max_level = (size_t)(log2(num));
    // printf("%d\n", (int)num);  // 524288
    // printf("%d\n", (int)total_num);  // 1048576
    // printf("%d\n", (int)max_level); // 19
    if(type == 1){
        gpu_cal_poly<<<block_num, thread_num>>>(A[flag].gv, A[1-flag].gv, data0[data_flag].gv, data1[data_flag].gv, res, one_rv, num, total_num, max_level);
    }else if(type == 2){
        gpu_cal_poly<<<block_num, thread_num>>>(A[flag].gv, A[1-flag].gv, B[flag].gv, B[1-flag].gv, data0[data_flag].gv, data1[data_flag].gv, data2[data_flag].gv, res, one_rv, num, total_num, max_level);
    }else if(type == 3){
        gpu_cal_poly<<<block_num, thread_num>>>(A[flag].gv, A[1-flag].gv, B[flag].gv, B[1-flag].gv, C[flag].gv, C[1-flag].gv, data0[data_flag].gv, data1[data_flag].gv, data2[data_flag].gv, data3[data_flag].gv, res, one_rv, num, total_num, max_level);
    }else{
        printf("Error type\n");
    }

    flag = 1- flag;

    for(int i=logn-7;i>0;i-=7){
        total_num = 1 << i;
        thread_num = 128;
        block_num = total_num / thread_num;
        if(total_num % thread_num != 0){
            block_num += 1;
        }
        num = total_num >> 1;
        max_level = (size_t)(log2(num));
        if(type == 1){
            gpu_cal_res<<<block_num, thread_num>>>(res, data0[data_flag].gv, data1[data_flag].gv, data0[1-data_flag].gv, data1[1-data_flag].gv, num, total_num, max_level);
        }else if(type == 2){
            gpu_cal_res<<<block_num, thread_num>>>(res, data0[data_flag].gv, data1[data_flag].gv, data2[data_flag].gv, data0[1-data_flag].gv, data1[1-data_flag].gv, data2[1-data_flag].gv, num, total_num, max_level);
        }else if(type == 3){
            gpu_cal_res<<<block_num, thread_num>>>(res, data0[data_flag].gv, data1[data_flag].gv, data2[data_flag].gv, data3[data_flag].gv, data0[1-data_flag].gv, data1[1-data_flag].gv, data2[1-data_flag].gv, data3[1-data_flag].gv, num, total_num, max_level);
        }else{
            printf("Error type\n");
        }
        data_flag = 1-data_flag;
    }

    return res;
}






/*  -----------------------------------------------------------      */