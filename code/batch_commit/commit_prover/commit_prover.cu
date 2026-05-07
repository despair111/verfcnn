#include "commit_prover.cuh"

/*  -----------------------------------------------------------      */

template<typename FieldT> 
__global__ void create_inv_two_logn_commit(libstl::vector<FieldT> *data){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    FieldT num = FieldT::from(1 << (idx+1));
    (*data)[idx] = FieldT::inverse(num);
}


template<typename FieldT> 
commit_prover<FieldT>::commit_prover(size_t logn){
    this->logn = logn;
    this->n = 1 << logn;
    this->logk = logn / 2;
    this->k = 1 << logk;

    new (&data) libstl::vector<FieldT>(n);

    new (&r0) libstl::vector<FieldT>(k);
    new (&r1) libstl::vector<FieldT>(k);

    new (&C1) libstl::vector<FieldT>(n*2); // 2 * k * k
    new (&C1_trans) libstl::vector<FieldT>(n*2);
    new (&C2_trans) libstl::vector<FieldT>(n*4);

    new (&Root_idx) libstl::vector<FieldT>(2*k);
    new (&R) libstl::vector<FieldT>(1);
    // new (&R) libstl::vector<FieldT>(2*k);

    // printf("%zu %zu\n", this->logn, this->logk);
    new (&gamma0) libstl::vector<FieldT>(k);

    new (&c_gamma0) libstl::vector<FieldT>(2*n);
    new (&c_1) libstl::vector<FieldT>(2*n);
    new (&y_gamma0) libstl::vector<FieldT>(n);
    new (&y_1) libstl::vector<FieldT>(n);

    new (&inv_two_logn) libstl::vector<FieldT>(logn);
    create_inv_two_logn_commit<<<1,logn>>>(inv_two_logn.gv);
    

}



/*  -----------------------------------------------------------      */

// template<typename FieldT> 
// __global__ void gpu_read_data(libstl::vector<FieldT>* src, libstl::vector<FieldT>* dst, size_t total_num){
//     size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
//     if(idx < total_num){
//         (*dst)[idx] = (*src)[idx];
//     }
// }


template<typename FieldT> 
__global__ void gpu_cal_r0r1(FieldT *r, libstl::vector<FieldT>* data, size_t start, size_t r_start, size_t count){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    // size_t num = idx + start;
    size_t num = idx;
    FieldT res = FieldT::one();
    FieldT one = FieldT::one();
    for(int i=0;i<count;i++){
        // if(idx == blockDim.x * gridDim.x - 1){
        //     printf("%d\n", (int)num);
        // }
        if(num & 1){
            res = res * r[r_start-i];
        }else{
            res = res * (one - r[r_start-i]);
        }
        num >>= 1;
    }
    (*data)[idx] = res;
}

template<typename FieldT> 
__global__ void gpu_cal_r0r1_logup(FieldT *r, libstl::vector<FieldT>* data, size_t start, size_t r_start, size_t count, libstl::vector<FieldT> *inv_two_log){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    // size_t num = idx + start;
    size_t num = idx;
    FieldT res = FieldT::one();
    FieldT one = FieldT::one();
    for(int i=0;i<count;i++){
        if(num & 1){
            res = res * (one - r[r_start-i]);
        }else{
            res = res * (one + r[r_start-i]);
        }
        num >>= 1;
    }
    (*data)[idx] = res * (*inv_two_log)[count-1];
}

template<typename FieldT> 
void commit_prover<FieldT>::read_data(libstl::vector<FieldT> src, FieldT *r, size_t type){
    size_t total_num = n;
    // size_t total_num = num;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    gpu_read_data<<<block_num, thread_num>>>(src.gv, data.gv, total_num);

    total_num = k;
    thread_num = 32;
    block_num = total_num / thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    if(type == 0){
        gpu_cal_r0r1<<<block_num, thread_num>>>(r, r0.gv, 0, logk-1, logk);
        gpu_cal_r0r1<<<block_num, thread_num>>>(r, r1.gv, k, logk*2-1, logk);
    }else{
        gpu_cal_r0r1_logup<<<block_num, thread_num>>>(r, r0.gv, 0, logk-1, logk, inv_two_logn.gv);
        gpu_cal_r0r1_logup<<<block_num, thread_num>>>(r, r1.gv, k, logk*2-1, logk, inv_two_logn.gv);
    } 

}

template<typename FieldT> 
void commit_prover<FieldT>::read_data_logup(libstl::vector<FieldT> src, FieldT *r, size_t type){
    size_t total_num = n;
    // size_t total_num = num;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    gpu_read_data<<<block_num, thread_num>>>(src.gv, data.gv, total_num);

    total_num = k;
    thread_num = 32;
    block_num = total_num / thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    if(type == 0){
        gpu_cal_r0r1<<<block_num, thread_num>>>(r, r0.gv, 0, logk-1, logk);
        gpu_cal_r0r1<<<block_num, thread_num>>>(r, r1.gv, k, logk*2-1, logk);
    }else{
        gpu_cal_r0r1_logup<<<block_num, thread_num>>>(r, r0.gv, 0, logk-1, logk-1, inv_two_logn.gv);
        gpu_cal_r0r1_logup<<<block_num, thread_num>>>(r, r1.gv, k, logk*2-1, logk, inv_two_logn.gv);
    } 

}

/*  -----------------------------------------------------------      */

template<typename FieldT> 
void commit_prover<FieldT>::commit(linear_encode<FieldT> linear_encode, merkle_tree<FieldT> mt){
    linear_encode.encode(data, k, C1, C1_trans);
    
    // linear_encode.encode(data, k, C1);
    // libstl::vector<scalar_t> tt;
    // size_t total_num = k*2*k;
    // size_t thread_num = 32;
    // size_t block_num = total_num / thread_num;
    // if(block_num == 0){
    //     block_num = 1;
    //     thread_num = total_num;
    // }
    // new (&tt) libstl::vector<scalar_t>(k*2*k);
    // create_V<<<block_num, thread_num>>>(tt.gv);

    linear_encode.encode(C1_trans, 2*k, C2_trans);

    // test1<<<1,1>>>(C1.gv);
    // test1<<<1,1>>>(C1_trans.gv);
    // test1<<<1,1>>>(C2_trans.gv);

    // libstl::vector<scalar_t> tt;
    // size_t total_num = 2*k*2*k;
    // size_t thread_num = 32;
    // size_t block_num = total_num / thread_num;
    // if(block_num == 0){
    //     block_num = 1;
    //     thread_num = total_num;
    // }
    // new (&tt) libstl::vector<scalar_t>(2*k*2*k);
    // create_V<<<block_num, thread_num>>>(tt.gv);

    mt.cal_tree(C2_trans, Root_idx, 2*k);
    mt.cal_tree(Root_idx, R, 1);

    // test1<<<1,1>>>(Root_idx.gv);
    // test1_1<<<1,1>>>(R.gv);

}

template<typename FieldT> 
void commit_prover<FieldT>::commit(pipeline_linear_encode<FieldT> linear_encode, pipeline_merkle_tree<FieldT> mt){
    linear_encode.encode(data, k, C1, C1_trans);


    linear_encode.encode(C1_trans, 2*k, C2_trans);

    mt.cal_tree(C2_trans, Root_idx, 2*k);
    mt.cal_tree(Root_idx, R, 1);


}



/*  -----------------------------------------------------------      */

template<typename FieldT> 
__global__ void gpu_cal_segment_mul(libstl::vector<FieldT> *C, libstl::vector<FieldT> *A, libstl::vector<FieldT> *B, size_t segment){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    (*C)[idx] = (*A)[idx / segment] * (*B)[idx];
}


template<typename FieldT> 
__global__ void gpu_cal_segment_sum_commit(libstl::vector<FieldT> *data, size_t sum_num, size_t segment){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t bid = blockIdx.x;
    size_t tid = threadIdx.x;
    __shared__ FieldT smem[128];
    if(sum_num >= 128){
        size_t gap = sum_num * segment / 128;
        size_t BLOCK_SIZE = 128;
        smem[tid] = (*data)[bid + tid * gap];
        __syncthreads();
        for(int i=BLOCK_SIZE >> 1;i>0;i>>=1){
            if(tid < i){
                smem[tid] = smem[tid] + smem[tid + i];
            }
            __syncthreads();
        }
        if(tid == 0){
            (*data)[bid] = smem[tid];
        }
    }else{
        size_t BLOCK_SIZE = sum_num;
        size_t segment_idx = idx / sum_num;
        size_t inner_idx = idx % sum_num;
        size_t gap = segment;
        smem[tid] = (*data)[segment_idx + inner_idx * gap];
        __syncthreads();
        for(int i=BLOCK_SIZE >> 1;i>0;i>>=1){
            if(tid % sum_num < i){
                smem[tid] = smem[tid] + smem[tid + i];
            }
            __syncthreads();
        }
        if(tid % sum_num == 0){
            (*data)[segment_idx] = smem[tid];
        }
    }

}

// template<typename FieldT> 
// __global__ void gpu_cal_segment_sum(libstl::vector<FieldT> *data, size_t sum_num, size_t segment){
//     size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
//     size_t bid = blockIdx.x;
//     size_t tid = threadIdx.x;
//     __shared__ FieldT smem[128];
//     if(sum_num >= 128){
//         // size_t gap = sum_num * segment / 128;
//         size_t BLOCK_SIZE = 128;
//         // smem[tid] = (*data)[bid + tid * gap];
//         smem[tid] = (*data)[bid * BLOCK_SIZE  + tid];
//         __syncthreads();
//         for(int i=BLOCK_SIZE >> 1;i>0;i>>=1){
//             if(tid < i){
//                 smem[tid] = smem[tid] + smem[tid + i];
//             }
//             __syncthreads();
//         }
//         if(tid == 0){
//             (*data)[bid] = smem[tid];
//         }
//     }else{
//         size_t BLOCK_SIZE = sum_num;
//         size_t segment_idx = idx / sum_num;
//         size_t inner_idx = idx % sum_num;
//         // size_t gap = segment;
//         smem[tid] = (*data)[segment_idx * BLOCK_SIZE + inner_idx];
//         __syncthreads();
//         for(int i=BLOCK_SIZE >> 1;i>0;i>>=1){
//             if(tid % sum_num < i){
//                 smem[tid] = smem[tid] + smem[tid + i];
//             }
//             __syncthreads();
//         }
//         if(tid % sum_num == 0){
//             (*data)[segment_idx] = smem[tid];
//         }
//     }

// }



template<typename FieldT> 
void commit_prover<FieldT>::cal_segment_reduce(libstl::vector<FieldT> C, libstl::vector<FieldT> A, libstl::vector<FieldT> B, size_t num, size_t segment){
    size_t total_num = num;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    gpu_cal_segment_mul<<<block_num, thread_num>>>(C.gv, A.gv, B.gv, segment);

    size_t sum_num = k;
    while(sum_num > 1){
        total_num = sum_num * segment;
        thread_num = 128;
        block_num = total_num / thread_num;
        if(block_num == 0){
            block_num = 1;
            thread_num = total_num;
        }
        gpu_cal_segment_sum_commit<<<block_num, thread_num>>>(C.gv, sum_num, segment);
        sum_num /= 128;
    }

}


template<typename FieldT> 
void commit_prover<FieldT>::read_gamma0_and_cal(libstl::vector<FieldT> src){
    size_t total_num = k;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    gpu_read_data<<<block_num, thread_num>>>(src.gv, gamma0.gv, total_num);
    // test1<<<1,1>>>(gamma0.gv);

    cal_segment_reduce(c_gamma0, gamma0, C1, 2*n, 2*k);
    cal_segment_reduce(c_1, r0, C1, 2*n, 2*k);

    cal_segment_reduce(y_gamma0, gamma0, data, n, k);
    cal_segment_reduce(y_1, r0, data, n, k);

    // test1<<<1,1>>>(c_gamma0.gv);
    // test1<<<1,1>>>(c_1.gv);
    // test1<<<1,1>>>(y_gamma0.gv);
    // test1<<<1,1>>>(y_1.gv);




}






/*  -----------------------------------------------------------      */


template<typename FieldT> 
void commit_prover<FieldT>::free(){
    data.free();

    r0.free();
    r1.free();

    C1.free();
    C1_trans.free();
    C2_trans.free();

    Root_idx.free();
    R.free();

    gamma0.free();

    c_gamma0.free();
    c_1.free();
    y_gamma0.free();
    y_1.free();

    inv_two_logn.free();
}



/*  -----------------------------------------------------------      */