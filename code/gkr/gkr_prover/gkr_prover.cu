#include "gkr_prover.cuh"


/*  -----------------------------------------------------------      */

template<typename FieldT> 
__global__ void gpu_init_G_1(libstl::vector<FieldT> *G, size_t total_num){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < total_num){
        (*G)[idx] = FieldT::one();
    }
}


template<typename FieldT> 
gkr_prover<FieldT>::gkr_prover(size_t bsz, size_t logn){
    this->bsz = bsz;
    this->logn = logn;
    this->n = 1 << logn;

    new (&data) libstl::vector<FieldT>(bsz * n * 2);

    new (&H) libstl::vector<FieldT>(bsz);

    new (&G) libstl::vector<FieldT>(bsz * n);
    new (&Ahg) libstl::vector<FieldT>(bsz * n);
    new (&Af1) libstl::vector<FieldT>(bsz * n);

    size_t total_num = bsz * n;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    if(total_num % thread_num != 0){
        block_num += 1;
    }
    gpu_init_G_1<<<block_num, thread_num>>>(G.gv, total_num);

    // U = (libstl::vector<FieldT> *)malloc(sizeof(libstl::vector<FieldT>) * 2);
    // V = (libstl::vector<FieldT> *)malloc(sizeof(libstl::vector<FieldT>) * 2);
    // for(int i=0;i<2;i++){
    //     new (&(U[i])) libstl::vector<FieldT>(bsz * n * 2);
    //     new (&(V[i])) libstl::vector<FieldT>(bsz * n * 2);
    // }

    U_flag = 0;
    V_flag = 0;

    // size_t total_num = bsz * n * 2;
    // size_t thread_num = 32;
    // size_t block_num = total_num / thread_num;
    // if(total_num % thread_num != 0){
    //     block_num += 1;
    // }
    // gpu_init_G_1<<<block_num, thread_num>>>(U[0].gv, total_num);
    // gpu_init_G_1<<<block_num, thread_num>>>(U[1].gv, total_num);
    // gpu_init_G_1<<<block_num, thread_num>>>(V[0].gv, total_num);
    // gpu_init_G_1<<<block_num, thread_num>>>(V[1].gv, total_num);

    new (&U) libstl::vector<FieldT>(bsz * n * 2);
    new (&V) libstl::vector<FieldT>(bsz * n * 2);
    total_num = bsz * n * 2;
    thread_num = 32;
    block_num = total_num / thread_num;
    if(total_num % thread_num != 0){
        block_num += 1;
    }
    gpu_init_G_1<<<block_num, thread_num>>>(U.gv, total_num);
    gpu_init_G_1<<<block_num, thread_num>>>(V.gv, total_num);

    cudaMalloc((void**)&res, 3 * bsz * sizeof(FieldT));

    new (&tmp_data) libstl::vector<FieldT>(bsz * n);
    new (&data0) libstl::vector<FieldT>(bsz * n);
    new (&data1) libstl::vector<FieldT>(bsz * n);
    new (&data2) libstl::vector<FieldT>(bsz * n);

    new (&V_u) libstl::vector<FieldT>(bsz);
    new (&V_v) libstl::vector<FieldT>(bsz);


}

/*  -----------------------------------------------------------      */

template<typename FieldT> 
__global__ void gpu_read_bsz_data(libstl::vector<FieldT> *dst, libstl::vector<FieldT> *src, size_t offset){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < offset){
        (*dst)[offset + idx] = (*src)[idx];
    }
}


template<typename FieldT> 
__global__ void gpu_cal_bsz_data(libstl::vector<FieldT> *data, size_t total_num){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t dst_idx = total_num + idx;
    if(idx < total_num){
        (*data)[dst_idx] = (*data)[dst_idx + dst_idx] * (*data)[dst_idx + dst_idx + 1];
    }
}


template<typename FieldT> 
__global__ void gpu_set_H(libstl::vector<FieldT> *dst, libstl::vector<FieldT> *src, size_t total_num){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < total_num){
        (*dst)[idx] = (*src)[idx + total_num];
    }
}


template<typename FieldT> 
void gkr_prover<FieldT>::read_data(libstl::vector<FieldT> src){
    size_t total_num = bsz * n;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    if(total_num % thread_num != 0){
        block_num += 1;
    }
    gpu_read_bsz_data<<<block_num, thread_num>>>(data.gv, src.gv, bsz * n);
    // test1<<<1,1>>>(data.gv);

    size_t num = n >> 1;
    while(num > 0){
        total_num = bsz * num;
        thread_num = 32;
        block_num = total_num / thread_num;
        if(total_num % thread_num != 0){
            block_num += 1;
        }
        gpu_cal_bsz_data<<<block_num, thread_num>>>(data.gv, total_num);
        num >>= 1;
    }
    // test1<<<1,1>>>(data.gv);

    total_num = bsz;
    thread_num = 32;
    block_num = total_num / thread_num;
    if(total_num % thread_num != 0){
        block_num += 1;
    }
    gpu_set_H<<<block_num, thread_num>>>(H.gv, data.gv, total_num);

}



/*  -----------------------------------------------------------      */


template<typename FieldT> 
__global__ void gpu_init_phase_one(libstl::vector<FieldT> *Ahg, libstl::vector<FieldT> *G, libstl::vector<FieldT> *data, size_t total_num, size_t bsz){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < total_num){
        size_t data_idx = total_num + idx;
        if(data_idx % 2 == 1){
            data_idx -= 1;
            (*Ahg)[idx] = FieldT::zero();
            return ;
        }else{
            data_idx += 1;
        }
        size_t z_idx = idx / 2;
        (*Ahg)[idx] = (*G)[z_idx] * (*data)[data_idx];
    }
}


template<typename FieldT> 
void gkr_prover<FieldT>::init_phase_one(size_t i){
    size_t total_num = (1 << (i+1)) * bsz;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    if(total_num % thread_num != 0){
        block_num += 1;
    }
    // printf("%d\n", (int)total_num);
    // test1<<<1,1>>>(G.gv);
    gpu_init_phase_one<<<block_num, thread_num>>>(Ahg.gv, G.gv, data.gv, total_num, bsz);
    // test1<<<1,1>>>(Ahg.gv);
    // test1_1<<<1,1>>>(data.gv);
}


/*  -----------------------------------------------------------      */


template<typename FieldT> 
__global__ void gpu_init_phase_two(libstl::vector<FieldT> *Af1, libstl::vector<FieldT> *G, libstl::vector<FieldT> *U, libstl::vector<FieldT> *data, size_t total_num, size_t bsz){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t one_bsz = total_num / bsz;
    size_t bsz_idx = idx / one_bsz;
    if(idx < total_num){
        size_t y_idx = total_num + idx;
        size_t x_idx = 0;
        if(y_idx % 2 == 1){
            x_idx = y_idx - 1;
        }else{
            x_idx = y_idx + 1;
            (*Af1)[idx] = FieldT::zero();
            return ;
        }
        size_t z_idx = idx / 2;
        (*Af1)[idx] = (*G)[z_idx] * (*U)[x_idx] * (*data)[bsz_idx];
    }
}



template<typename FieldT> 
__global__ void gpu_read_V_uv(libstl::vector<FieldT> *dst, libstl::vector<FieldT> *src, size_t total_num){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < total_num){
        (*dst)[idx] = (*src)[idx];
    }
}


template<typename FieldT> 
void gkr_prover<FieldT>::init_phase_two(size_t i){
    size_t total_num = (1 << (i+1)) * bsz;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    if(total_num % thread_num != 0){
        block_num += 1;
    }
    // test1<<<1,1>>>(tmp_data.gv);
    gpu_init_phase_two<<<block_num, thread_num>>>(Af1.gv, G.gv, U.gv, tmp_data.gv, total_num, bsz);

    total_num = bsz;
    thread_num = 32;
    block_num = total_num / thread_num;
    if(total_num % thread_num != 0){
        block_num += 1;
    }
    gpu_read_V_uv<<<block_num, thread_num>>>(V_u.gv, tmp_data.gv, total_num);

}


/*  -----------------------------------------------------------      */

template<typename FieldT> 
__global__ void gpu_cal_phase_one_data012(
    libstl::vector<FieldT> *src, libstl::vector<FieldT> *dst, libstl::vector<FieldT> *Ahg, libstl::vector<FieldT> *data0, libstl::vector<FieldT> *data1, libstl::vector<FieldT> *data2,
    FieldT *r, size_t total_num, size_t bsz, size_t k
){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < total_num){
        size_t sumcheck_len = (total_num + total_num) / bsz;
        size_t half = sumcheck_len >> 1;
        size_t bsz_idx = idx / half;
        size_t inner_idx = idx % half;
        size_t src_offset = 0;
        if(k == 0){
            src_offset = total_num + total_num;
        }
        // FieldT t0 = (*src)[idx + src_offset];
        // FieldT t1 = (*src)[idx + src_offset + total_num];
        // FieldT f0 = (*Ahg)[idx];
        // FieldT f1 = (*Ahg)[idx + total_num];
        FieldT t0 = (*src)[src_offset + bsz_idx * sumcheck_len + inner_idx];
        FieldT t1 = (*src)[src_offset + bsz_idx * sumcheck_len + inner_idx + half];
        FieldT f0 = (*Ahg)[bsz_idx * sumcheck_len + inner_idx];
        FieldT f1 = (*Ahg)[bsz_idx * sumcheck_len + inner_idx + half];
        // if(idx < 2){
        //     printf("%lu %lu %lu %lu\n", t0, t1, f0, f1);
        // }
        
        FieldT rr = r[0];
        (*dst)[idx] = (t1-t0) * rr + t0;
        (*Ahg)[idx] = (f1-f0) * rr + f0;
        // printf("%lu\n", (*dst)[idx]);

        (*data0)[idx] = t0 * f0;
        (*data1)[idx] = t1 * f1;
        (*data2)[idx] = (t1 + t1 - t0) * (f1 + f1 - f0);

        // if(idx == 0){
        //     printf("%lu\n", (*data2)[idx]);
        // }
    }

}

template<typename FieldT> 
__global__ void gpu_cal_segment_sum(libstl::vector<FieldT> *data, size_t sum_num, size_t segment, size_t total_num){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < total_num){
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
    

}


template<typename FieldT> 
__global__ void gpu_res(FieldT* res, libstl::vector<FieldT>* data0, libstl::vector<FieldT>* data1, libstl::vector<FieldT>* data2, size_t total_num){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < total_num){
        res[idx*3+0] = (*data0)[idx];
        res[idx*3+1] = (*data1)[idx];
        res[idx*3+2] = (*data2)[idx];
    }
}


template<typename FieldT> 
__global__ void gpu_updata_UV(libstl::vector<FieldT> *UV, FieldT* r, size_t total_num, size_t bsz){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < total_num){
        size_t dst_idx = idx + total_num;
        size_t src_idx = dst_idx >> 1;
        // printf("%lu\n", r[0]);
        if(idx % 2 == 0){
            (*UV)[dst_idx] = (*UV)[src_idx] * (FieldT::one() - r[0]);
        }else{
            (*UV)[dst_idx] = (*UV)[src_idx] * r[0];
        } 
    }
}



template<typename FieldT> 
FieldT *gkr_prover<FieldT>::cal_poly_phase_one(FieldT *r, size_t i, size_t k){
    size_t total_num = (1 << (i-k)) * bsz;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    // if(block_num == 0){
    //     block_num = 1;
    //     thread_num = total_num;
    // }
    if(total_num % thread_num != 0){
        block_num += 1;
    }
    if(k == 0){
        // printf("total_num=%d\n", (int)total_num);
        gpu_cal_phase_one_data012<<<block_num, thread_num>>>(data.gv, tmp_data.gv, Ahg.gv, data0.gv, data1.gv, data2.gv, r, total_num, bsz, k);
    }else{
        // printf("111111\n");
        gpu_cal_phase_one_data012<<<block_num, thread_num>>>(tmp_data.gv, tmp_data.gv, Ahg.gv, data0.gv, data1.gv, data2.gv, r, total_num, bsz, k);
    }
    size_t sum_num = 1 << (i-k);
    while(sum_num > 1){
        total_num = sum_num * bsz;
        thread_num = 128;
        block_num = total_num / thread_num;
        // if(block_num == 0){
        //     block_num = 1;
        //     thread_num = total_num;
        // }
        if(total_num % thread_num != 0){
            block_num += 1;
        }
        gpu_cal_segment_sum<<<block_num, thread_num>>>(data0.gv, sum_num, bsz, total_num);
        gpu_cal_segment_sum<<<block_num, thread_num>>>(data1.gv, sum_num, bsz, total_num);
        gpu_cal_segment_sum<<<block_num, thread_num>>>(data2.gv, sum_num, bsz, total_num);
        sum_num /= 128;
    }
    // test1<<<1,1>>>(data0.gv);
    // test1<<<1,1>>>(data1.gv);
    total_num = bsz;
    thread_num = 128;
    block_num = total_num / thread_num;
    // if(block_num == 0){
    //     block_num = 1;
    //     thread_num = total_num;
    // }
    if(total_num % thread_num != 0){
        block_num += 1;
    }
    gpu_res<<<block_num,thread_num>>>(this->res, this->data0.gv, this->data1.gv, this->data2.gv, total_num);


    // 还需要更新U
    total_num = (1 << (k+1)) * bsz;
    thread_num = 32;
    block_num = total_num / thread_num;
    // if(block_num == 0){
    //     block_num = 1;
    //     thread_num = total_num;
    // }
    if(total_num % thread_num != 0){
        block_num += 1;
    }
    // printf("total_num=%d\n",(int)total_num);
    gpu_updata_UV<<<block_num, thread_num>>>(U.gv, r, total_num, bsz);
    // test1<<<1,1>>>(U.gv);

    return this->res;
}





/*  -----------------------------------------------------------      */

template<typename FieldT> 
__global__ void gpu_cal_phase_two_data012(
    libstl::vector<FieldT> *src, libstl::vector<FieldT> *dst, libstl::vector<FieldT> *Af1, libstl::vector<FieldT> *data0, libstl::vector<FieldT> *data1, libstl::vector<FieldT> *data2,
    FieldT *r, size_t total_num, size_t bsz, size_t k
){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < total_num){
        size_t sumcheck_len = (total_num + total_num) / bsz;
        size_t half = sumcheck_len >> 1;
        size_t bsz_idx = idx / half;
        size_t inner_idx = idx % half;
        size_t src_offset = 0;
        if(k == 0){
            src_offset = total_num + total_num;
        }

        FieldT t0 = (*src)[src_offset + bsz_idx * sumcheck_len + inner_idx];
        FieldT t1 = (*src)[src_offset + bsz_idx * sumcheck_len + inner_idx + half];
        FieldT f0 = (*Af1)[bsz_idx * sumcheck_len + inner_idx];
        FieldT f1 = (*Af1)[bsz_idx * sumcheck_len + inner_idx + half];

        
        FieldT rr = r[0];
        (*dst)[idx] = (t1-t0) * rr + t0;
        (*Af1)[idx] = (f1-f0) * rr + f0;
        // printf("%lu\n", (*dst)[idx]);
        // printf("%lu\n", (*dst)[idx]);

        (*data0)[idx] = t0 * f0;
        (*data1)[idx] = t1 * f1;
        (*data2)[idx] = (t1 + t1 - t0) * (f1 + f1 - f0);
    }

}


template<typename FieldT> 
FieldT *gkr_prover<FieldT>::cal_poly_phase_two(FieldT *r, size_t i, size_t k){
    size_t total_num = (1 << (i-k)) * bsz;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    // if(block_num == 0){
    //     block_num = 1;
    //     thread_num = total_num;
    // }
    if(total_num % thread_num != 0){
        block_num += 1;
    }
    if(k == 0){
        gpu_cal_phase_two_data012<<<block_num, thread_num>>>(data.gv, tmp_data.gv, Af1.gv, data0.gv, data1.gv, data2.gv, r, total_num, bsz, k);
    }else{
        gpu_cal_phase_two_data012<<<block_num, thread_num>>>(tmp_data.gv, tmp_data.gv, Af1.gv, data0.gv, data1.gv, data2.gv, r, total_num, bsz, k);
    }


    size_t sum_num = 1 << (i-k);
    while(sum_num > 1){
        total_num = sum_num * bsz;
        thread_num = 128;
        block_num = total_num / thread_num;
        // if(block_num == 0){
        //     block_num = 1;
        //     thread_num = total_num;
        // }
        if(total_num % thread_num != 0){
            block_num += 1;
        }
        gpu_cal_segment_sum<<<block_num, thread_num>>>(data0.gv, sum_num, bsz, total_num);
        gpu_cal_segment_sum<<<block_num, thread_num>>>(data1.gv, sum_num, bsz, total_num);
        gpu_cal_segment_sum<<<block_num, thread_num>>>(data2.gv, sum_num, bsz, total_num);
        sum_num /= 128;
    }
    // test1<<<1,1>>>(data0.gv);
    // test1<<<1,1>>>(data1.gv);
    total_num = bsz;
    thread_num = 128;
    block_num = total_num / thread_num;
    // if(block_num == 0){
    //     block_num = 1;
    //     thread_num = total_num;
    // }
    if(total_num % thread_num != 0){
        block_num += 1;
    }
    gpu_res<<<block_num,thread_num>>>(this->res, this->data0.gv, this->data1.gv, this->data2.gv, total_num);


    // 还需要更新U
    total_num = (1 << (k+1)) * bsz;
    thread_num = 32;
    block_num = total_num / thread_num;
    // if(block_num == 0){
    //     block_num = 1;
    //     thread_num = total_num;
    // }
    if(total_num % thread_num != 0){
        block_num += 1;
    }
    gpu_updata_UV<<<block_num, thread_num>>>(V.gv, r, total_num, bsz);


    return this->res;
}







/*  -----------------------------------------------------------      */


template<typename FieldT> 
__global__ void gpu_updata_G(libstl::vector<FieldT> *G, libstl::vector<FieldT> *U, libstl::vector<FieldT> *V, FieldT *alpha_beta, size_t total_num){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < total_num){
        size_t src_idx = idx + total_num;
        (*G)[idx] = alpha_beta[0] * (*U)[src_idx] + alpha_beta[1] * (*V)[src_idx];
    }
}


template<typename FieldT> 
void gkr_prover<FieldT>::cal_alpha_beta(FieldT *alpha_beta, size_t i){
    size_t total_num = bsz;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    if(total_num % thread_num != 0){
        block_num += 1;
    }
    gpu_read_V_uv<<<block_num, thread_num>>>(V_v.gv, tmp_data.gv, total_num);
    // test1<<<1,1>>>(V_u.gv);
    // test1<<<1,1>>>(V_v.gv);

    total_num = (1 << (i+1)) * bsz;
    thread_num = 32;
    block_num = total_num / thread_num;
    if(total_num % thread_num != 0){
        block_num += 1;
    }
    // printf("total_num=%d\n", int(total_num));
    gpu_updata_G<<<block_num, thread_num>>>(G.gv, U.gv, V.gv, alpha_beta, total_num);
    // test1<<<1,1>>>(U.gv);
    // test1<<<1,1>>>(V.gv);
    // test1<<<1,1>>>(G.gv);
}




/*  -----------------------------------------------------------      */


template<typename FieldT> 
void gkr_prover<FieldT>::free(){
    data.free();
    H.free();
    G.free();
    Ahg.free();
    Af1.free();
    U.free();
    V.free();

    tmp_data.free();
    data0.free();
    data1.free();
    data2.free();

    cudaFree(res);
    res = nullptr;

    V_u.free();
    V_v.free();
}



/*  -----------------------------------------------------------      */

