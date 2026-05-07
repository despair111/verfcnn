#include "logup_prover.cuh"




/*  -----------------------------------------------------------      */
template<typename FieldT> 
__global__ void create_inv_two_logn(libstl::vector<FieldT> *data){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    FieldT num = FieldT::from(1 << (idx+1));
    (*data)[idx] = FieldT::inverse(num);
}

template<typename FieldT> 
__global__ void gpu_init_vector_1(libstl::vector<FieldT> *data){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    (*data)[idx] = FieldT::one();
}


template<typename FieldT> 
logup_prover<FieldT>::logup_prover(size_t logn){
    this->logn = logn;
    this->n = 1 << logn;

    size_t total_num = 0;
    size_t block_num = 0;
    size_t thread_num = 0;

    new (&p_data) libstl::vector<FieldT>(n << 1);
    new (&q_data) libstl::vector<FieldT>(n << 1);
    new (&Lk) libstl::vector<FieldT>(n);
    new (&Lk_tmp) libstl::vector<FieldT>(n);

    total_num = n;
    thread_num = 32;
    block_num = total_num / thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    gpu_init_vector_1<<<block_num, thread_num>>>(Lk.gv);
    gpu_init_vector_1<<<block_num, thread_num>>>(Lk_tmp.gv);

    new (&inv_two_logn) libstl::vector<FieldT>(logn);

    create_inv_two_logn<<<1,logn>>>(inv_two_logn.gv);

    cudaMalloc((void**)&send_p, 2 * sizeof(FieldT));  
    cudaMalloc((void**)&send_q, 2 * sizeof(FieldT));

    cudaMalloc((void**)&r, 1 * sizeof(FieldT));  
    cudaMalloc((void**)&lambda, 1 * sizeof(FieldT));

    new (&p_data_sum) libstl::vector<FieldT>(n << 1);
    new (&q_data_sum) libstl::vector<FieldT>(n << 1);

    cudaMalloc((void**)&poly_res, 4 * sizeof(FieldT));


    // Lk = (libstl::vector<FieldT> *)malloc(sizeof(libstl::vector<FieldT>) * logn);
    // for(int i=0;i<logn;i++){
    //     total_num = 1 << (i+1);
    //     new (&(Lk[i])) libstl::vector<FieldT>(total_num);
    //     thread_num = 32;
    //     block_num = total_num / thread_num;
    //     if(block_num == 0){
    //         block_num = 1;
    //         thread_num = total_num;
    //     }
    //     gpu_init_vector_1<<<block_num, thread_num>>>(Lk[i].gv);
    // }


}


/*  -----------------------------------------------------------      */

template<typename FieldT> 
__global__ void gpu_read_p_q_data(libstl::vector<FieldT> *src, libstl::vector<FieldT> *dst, size_t offset){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    (*dst)[idx + offset] = (*src)[idx];
}



template<typename FieldT> 
__global__ void gpu_cal_next_level_p_q_data(libstl::vector<FieldT> *p_data, libstl::vector<FieldT> *q_data, size_t start){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t dst_idx = idx + start;
    size_t left = dst_idx + dst_idx;
    size_t right = left + 1;
    FieldT left_p = (*p_data)[left];
    FieldT left_q = (*q_data)[left];
    FieldT right_p = (*p_data)[right];
    FieldT right_q = (*q_data)[right];

    (*p_data)[dst_idx] = left_p * right_q + left_q * right_p;
    (*q_data)[dst_idx] = left_q * right_q;

}



template<typename FieldT> 
void logup_prover<FieldT>::read_p_q_data(libstl::vector<FieldT> p_src, libstl::vector<FieldT> q_src){
    size_t total_num = n;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    gpu_read_p_q_data<<<block_num, thread_num>>>(p_src.gv, p_data.gv, n);
    gpu_read_p_q_data<<<block_num, thread_num>>>(q_src.gv, q_data.gv, n);

    size_t num = n >> 1;
    while(num > 0){
        total_num = num;
        thread_num = 32;
        block_num = total_num / thread_num;
        if(block_num == 0){
            block_num = 1;
            thread_num = total_num;
        }
        gpu_cal_next_level_p_q_data<<<block_num,thread_num>>>(p_data.gv, q_data.gv, total_num);

        num >>= 1;
    }
    // test5<<<1,1>>>(p_data.gv);
    // test1<<<1,1>>>(p_data.gv);
    // test1<<<1,1>>>(q_data.gv);
    set_send_p_q(p_data, q_data, 2, 2);
    // test0<<<1,1>>>(send_p);
}



/*  -----------------------------------------------------------      */

template<typename FieldT> 
__global__ void gpu_set_send_p_q(FieldT *dst, libstl::vector<FieldT> *src, size_t offset){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    dst[idx] = (*src)[idx + offset];
}



template<typename FieldT> 
void logup_prover<FieldT>::set_send_p_q(libstl::vector<FieldT> p_src, libstl::vector<FieldT> q_src, size_t offset_p, size_t offset_q){
    gpu_set_send_p_q<<<1,2>>>(send_p, p_src.gv, offset_p);
    gpu_set_send_p_q<<<1,2>>>(send_q, q_src.gv, offset_q);
}


/*  -----------------------------------------------------------      */


template<typename FieldT> 
__global__ void gpu_read_r_lambda(FieldT *one_r, FieldT *one_lambda, FieldT *r, FieldT *lambda){
    r[0] = one_r[0];
    lambda[0] = one_lambda[0];
}


// template<typename FieldT> 
// __global__ void gpu_updata_Lk(libstl::vector<FieldT> *Lk, FieldT *r, size_t start, libstl::vector<FieldT> *inv_two_logn, int place){ // place是位的位置
//     size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
//     FieldT res = (*Lk)[idx + start];
//     res = res * (*inv_two_logn)[0];
//     size_t now = idx >> place;
//     if(now & 1){
//         res = res * (FieldT::one() - r[0]);
//     }else{
//         res = res * (FieldT::one() + r[0]);
//     }
//     (*Lk)[idx + start] = res;
// }


template<typename FieldT> 
__global__ void gpu_updata_Lk(libstl::vector<FieldT> *Lk, FieldT *r, size_t total_num, size_t inner){ // place是位的位置
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t dst_idx = idx + total_num;
    size_t src_idx = dst_idx / 2;
    if(dst_idx % 2 == 1){
        (*Lk)[dst_idx] = (*Lk)[src_idx] * (FieldT::one() - r[0]);
    }else{
        (*Lk)[dst_idx] = (*Lk)[src_idx] * (FieldT::one() + r[0]);
    }
    // (*Lk)[idx + start] = res;
}

template<typename FieldT> 
__global__ void gpu_updata_Lk_adv(libstl::vector<FieldT> *Lk, libstl::vector<FieldT> *Lk_tmp, FieldT *r, size_t start, libstl::vector<FieldT> *inv_two_logn, size_t level){ // place是位的位置
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t dst_idx = idx + start;
    size_t src_idx = dst_idx / 2; 
    FieldT res = (*Lk_tmp)[src_idx];
    res = res * (*inv_two_logn)[level-1];
    if(dst_idx % 2 == 1){
        (*Lk)[dst_idx] = res * (FieldT::one() - r[0]);
    }else{
        (*Lk)[dst_idx] = res * (FieldT::one() + r[0]);
    }
    // size_t now = idx >> place;
    // if(now & 1){
    //     res = res * (FieldT::one() - r[0]);
    // }else{
    //     res = res * (FieldT::one() + r[0]);
    // }
    // (*Lk)[idx + start] = res;
}



template<typename FieldT> 
void logup_prover<FieldT>::read_r_lambda(FieldT *one_r, FieldT *one_lambda, size_t level){
    gpu_read_r_lambda<<<1,1>>>(one_r, one_lambda, r, lambda);
    size_t total_num = 1 << level;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    size_t start = total_num;
    // gpu_updata_Lk<<<block_num,thread_num>>>(Lk.gv, one_r, start, inv_two_logn.gv, 0);
    // printf("%d %d\n", (int)start, (int)(0));
    // test6<<<1,1>>>(Lk.gv, start, total_num);
    gpu_updata_Lk_adv<<<block_num,thread_num>>>(Lk.gv, Lk_tmp.gv, one_r, start, inv_two_logn.gv, level);
}



/*  -----------------------------------------------------------      */


template<typename FieldT> 
__global__ void gpu_updata_Lk_pq_create_sum(
    libstl::vector<FieldT> *Lk, libstl::vector<FieldT> *p_data, libstl::vector<FieldT> *q_data, libstl::vector<FieldT> *p_data_sum, libstl::vector<FieldT> *q_data_sum,
    libstl::vector<FieldT> *inv_two_logn, FieldT *one_rho, size_t start_Lk, size_t start_pq, size_t total_num
){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    FieldT p_left = (*p_data)[start_pq + idx + idx];
    FieldT p_right = (*p_data)[start_pq + idx + idx + 1];
    FieldT q_left = (*q_data)[start_pq + idx + idx];
    FieldT q_right = (*q_data)[start_pq + idx + idx + 1];

    FieldT p_left_1 = (*p_data)[start_pq + idx + idx + total_num*2];
    FieldT p_right_1 = (*p_data)[start_pq + idx + idx + 1 + total_num*2];
    FieldT q_left_1 = (*q_data)[start_pq + idx + idx + total_num*2];
    FieldT q_right_1 = (*q_data)[start_pq + idx + idx + 1 + total_num*2];

    // if(idx == 0){
    //     printf("%d %d %d %d %d %d\n", (int)(start_pq + idx + idx), (int)(start_pq + idx + idx + 1), (int)(start_pq + idx + idx + total_num*2), (int)(start_pq + idx + idx + total_num*2 + 1), (int)(start_Lk + idx), (int)(start_Lk + idx + total_num));
    // }

    FieldT now_Lk = (*Lk)[start_Lk + idx];
    FieldT now_Lk_1 = (*Lk)[start_Lk + idx + total_num];

    FieldT inv_two = (*inv_two_logn)[0];
    FieldT inv_two_3 = (*inv_two_logn)[2];

    (*Lk)[start_Lk + idx] = ((now_Lk - now_Lk_1) * one_rho[0] + now_Lk + now_Lk_1) * inv_two;
    (*p_data)[start_pq + idx + idx] = ((p_left - p_left_1) * one_rho[0] + p_left + p_left_1) * inv_two;
    (*p_data)[start_pq + idx + idx + 1] = ((p_right - p_right_1) * one_rho[0] + p_right + p_right_1) * inv_two;
    (*q_data)[start_pq + idx + idx] = ((q_left - q_left_1) * one_rho[0] + q_left + q_left_1) * inv_two;
    (*q_data)[start_pq + idx + idx + 1] = ((q_right - q_right_1) * one_rho[0] + q_right + q_right_1) * inv_two;


    // -1  f(-1)
    size_t offset = 0;
    (*p_data_sum)[offset + idx] = (p_left_1 * q_right_1 + p_right_1 * q_left_1) * now_Lk_1;
    (*q_data_sum)[offset + idx] = q_left_1 * q_right_1 * now_Lk_1;


    // 0   f(0)
    offset += total_num;
    (*p_data_sum)[offset + idx] = ((p_left + p_left_1) * (q_right + q_right_1) + (p_right + p_right_1) * (q_left + q_left_1)) * (now_Lk + now_Lk_1) * inv_two_3;
    (*q_data_sum)[offset + idx] = (q_left + q_left_1) * (q_right + q_right_1) * (now_Lk + now_Lk_1) * inv_two_3;


    // 1   f(1)
    offset += total_num;
    (*p_data_sum)[offset + idx] = (p_left * q_right + p_right * q_left) * now_Lk;
    (*q_data_sum)[offset + idx] = q_left * q_right * now_Lk;



    // 2   f(2)
    offset += total_num;
    (*p_data_sum)[offset + idx] = ((p_left + p_left + p_left - p_left_1) * (q_right + q_right + q_right - q_right_1) + (p_right + p_right + p_right - p_right_1) * (q_left + q_left + q_left - q_left_1)) * (now_Lk + now_Lk + now_Lk - now_Lk_1) * inv_two_3;
    (*q_data_sum)[offset + idx] = (q_left + q_left + q_left - q_left_1) * (q_right + q_right + q_right - q_right_1) * (now_Lk + now_Lk + now_Lk - now_Lk_1) * inv_two_3;

}

template<typename FieldT> 
__global__ void gpu_cal_segment_sum(libstl::vector<FieldT> *data, size_t sum_num, size_t segment){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t bid = blockIdx.x;
    size_t tid = threadIdx.x;
    __shared__ FieldT smem[128];
    if(sum_num >= 128){
        // size_t gap = sum_num * segment / 128;
        size_t BLOCK_SIZE = 128;
        // smem[tid] = (*data)[bid + tid * gap];
        smem[tid] = (*data)[bid * BLOCK_SIZE  + tid];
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
        // size_t gap = segment;
        smem[tid] = (*data)[segment_idx * BLOCK_SIZE + inner_idx];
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


template<typename FieldT> 
__global__ void gpu_combine_poly(FieldT *dst, libstl::vector<FieldT> *A, libstl::vector<FieldT> *B, FieldT *lambda){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    dst[idx] = (*A)[idx] + lambda[0] * (*B)[idx];
}

template<typename FieldT> 
__global__ void gpu_cal_test(libstl::vector<FieldT> *Lk, libstl::vector<FieldT> *p_data, libstl::vector<FieldT> *q_data, size_t start_Lk, size_t start_pq){
    // printf("%d %d\n", (int)start_Lk, (int)start_pq);
    FieldT res = FieldT::zero();
    res = res + (*p_data)[start_pq + 0] * (*q_data)[start_pq + 1] + (*p_data)[start_pq + 1] * (*q_data)[start_pq + 0];
    printf("res=%lu\n", res);

}


template<typename FieldT> 
FieldT *logup_prover<FieldT>::cal_poly(FieldT *one_rho, size_t level, size_t inner){
    // 更新sumcheck内部参数，并创造求和的式子
    size_t start_Lk = 1 << level;
    size_t start_pq = 1 << (level+1);
    size_t total_num = 1 << (level-inner-1);
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    // printf("start_Lk=%d start_pq=%d total_num=%d block_num=%d thread_num=%d\n", (int)start_Lk, (int)start_pq, (int)total_num, (int)block_num, (int)thread_num);
    // test6<<<1,1>>>(Lk.gv, start_Lk, start_Lk);
    // test6<<<1,1>>>(p_data.gv, start_pq, start_pq);
    // if(level == 2 && inner == 0){
    //     gpu_cal_test<<<1,1>>>(Lk.gv, p_data.gv, q_data.gv, start_Lk, start_pq);
    // }
    gpu_updata_Lk_pq_create_sum<<<block_num, thread_num>>>(Lk.gv, p_data.gv, q_data.gv, p_data_sum.gv, q_data_sum.gv, inv_two_logn.gv, one_rho, start_Lk, start_pq, total_num);
    // if(level == 2 && inner == 0){
    //     test6<<<1,1>>>(p_data_sum.gv, 0, 8);
    // }

    // 求和  0123对应 -1 0 1 2
    size_t num = total_num;
    size_t segment = 4;  // 三次多项式
    while(num > 1){
        total_num = num * segment;  
        thread_num = 128;
        block_num = total_num / thread_num;
        if(block_num == 0){
            block_num = 1;
            thread_num = total_num;
        }
        gpu_cal_segment_sum<<<block_num, thread_num>>>(p_data_sum.gv, num, segment);
        gpu_cal_segment_sum<<<block_num, thread_num>>>(q_data_sum.gv, num, segment);

        num /= 128;
    }
    gpu_combine_poly<<<1,segment>>>(poly_res, p_data_sum.gv, q_data_sum.gv, lambda);

    // if(level == 2 && inner == 0){
    //     test6<<<1,1>>>(p_data_sum.gv, 0, 4);
    // }

    // test1<<<1,1>>>(p_data_sum.gv);
    // test1<<<1,1>>>(q_data_sum.gv);
    // test0_0<<<1,1>>>(poly_res);


    // if(level != logn-1){
    //     total_num = start_Lk*2;
    //     thread_num = 32;
    //     block_num = total_num / thread_num;
    //     if(block_num == 0){
    //         block_num = 1;
    //         thread_num = total_num;
    //     }
    //     // gpu_updata_Lk<<<block_num,thread_num>>>(Lk.gv, one_rho, start_Lk*2, inv_two_logn.gv, level-inner);
    //     gpu_updata_Lk<<<block_num,thread_num>>>(Lk.gv, one_rho, start_Lk*2, inv_two_logn.gv, level-inner);
    //     // printf("%d %d\n", (int)( start_Lk*2), (int)(level-inner));
    //     // printf("111111\n");
    // }

    if(level != logn-1){
        total_num = 1 << (inner+1);
        thread_num = 32;
        block_num = total_num / thread_num;
        if(block_num == 0){
            block_num = 1;
            thread_num = total_num;
        }
        gpu_updata_Lk<<<block_num,thread_num>>>(Lk_tmp.gv, one_rho, total_num, inner);
    }

    if(level-1 == inner){
        // printf("start_pq=%d\n", start_pq);
        set_send_p_q(p_data, q_data, start_pq, start_pq);
        // test1<<<1,1>>>(p_data.gv);
        // test1<<<1,1>>>(q_data.gv);
        // test0<<<1,1>>>(send_p);
    }



    return poly_res;
}
    


/*  -----------------------------------------------------------      */

template<typename FieldT> 
void logup_prover<FieldT>::free(){
    p_data.free();
    q_data.free();
    inv_two_logn.free();

    cudaFree(send_p); 
    send_p = nullptr;
    cudaFree(send_q);
    send_q = nullptr;

    Lk.free();
    Lk_tmp.free();

    cudaFree(r);
    r = nullptr;
    cudaFree(lambda);
    lambda = nullptr;

    p_data_sum.free();
    q_data_sum.free();
    cudaFree(poly_res);
    poly_res = nullptr;
}



/*  -----------------------------------------------------------      */

