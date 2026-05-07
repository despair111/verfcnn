#include "gkr_verifier.cuh"


/*  -----------------------------------------------------------      */

template<typename FieldT> 
__global__ void cal_inv_2(FieldT *data){
    FieldT two = FieldT::from(2);
    data[0] = FieldT::inverse(two);
}


template<typename FieldT> 
__global__ void gpu_init_FieldT_0(FieldT *data, size_t total_num){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    data[idx] = FieldT::from(0);
}


template<typename FieldT> 
gkr_verifier<FieldT>::gkr_verifier(size_t bsz, size_t logn){
    this->bsz = bsz;
    this->logn = logn;
    this->n = 1 << logn;

    cudaMalloc((void**)&one_u, 1 * sizeof(FieldT));
    cudaMalloc((void**)&one_v, 1 * sizeof(FieldT));

    cudaMalloc((void**)&alpha_beta, 2 * sizeof(FieldT));

    cudaMalloc((void**)&u, logn * sizeof(FieldT));
    cudaMalloc((void**)&v, logn * sizeof(FieldT));

    u_idx = 0;
    v_idx = 0;

    cudaMalloc((void**)&(this->inv_two), 1 * sizeof(FieldT));
    cal_inv_2<<<1,1>>>(this->inv_two);

    cudaMalloc((void**)&(this->abc), 3 * bsz * sizeof(FieldT));

    cudaMalloc((void**)&(this->H), bsz * sizeof(FieldT));
    size_t total_num = bsz;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    if(total_num % thread_num != 0){
        block_num += 1;
    }
    gpu_init_FieldT_0<<<block_num, thread_num>>>(H, total_num);
}




/*  -----------------------------------------------------------      */


template<typename FieldT> 
void gkr_verifier<FieldT>::set_uv_idx(){
    u_idx = 0;
    v_idx = 0;
}



/*  -----------------------------------------------------------      */


template<typename FieldT> 
__global__ void gpu_gen_random_value(FieldT *one, FieldT *data, size_t idx, size_t value){
    one[0] = FieldT::from(value);
    data[idx] = FieldT::from(value);
}


template<typename FieldT> 
FieldT* gkr_verifier<FieldT>::gen_random_u(){
    gpu_gen_random_value<<<1,1>>>(one_u, u, u_idx, 2);
    u_idx += 1;
    return one_u;
}


template<typename FieldT> 
FieldT* gkr_verifier<FieldT>::gen_random_v(){
    gpu_gen_random_value<<<1,1>>>(one_v, v, v_idx, 2);
    v_idx += 1;
    return one_v;
}


template<typename FieldT> 
__global__ void gpu_gen_alpha_beta(FieldT *alpha_beta, size_t value){
    alpha_beta[0] = FieldT::from(value);
    alpha_beta[1] = FieldT::from(value);
}

template<typename FieldT> 
FieldT* gkr_verifier<FieldT>::gen_alpha_beta(){
    gpu_gen_alpha_beta<<<1,1>>>(alpha_beta, 2);
    return alpha_beta;
}


/*  -----------------------------------------------------------      */

template<typename FieldT> 
__global__ void gpu_check(FieldT *H, FieldT *res, size_t i, size_t k, size_t total_num){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if(idx < total_num){
    //     FieldT tmp = res[3*idx] + res[3*idx + 1];
    //     if(tmp == H[idx]){
    //         // printf("sumcheck success!\n");
    //         // printf("%d %d %d sumcheck success!\n", (int)i, (int)k, (int)idx);
    //     }else{
    //         // printf("%d sumcheck failed!\n", (int)idx);
    //         printf("%d %d %d sumcheck failed!\n", (int)i, (int)k, (int)idx);
    //         // printf("%lu\n", res[3*idx + 1]);
    //         // printf("%lu\n", H[idx]);  // 2075673600
    //         // printf("%lu\n", tmp);  //    4151347200
    //     }
    // }
}

template<typename FieldT> 
__global__ void gpu_check_1(FieldT *H, FieldT *res, size_t i, size_t k, size_t total_num){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if(idx < total_num){
    //     FieldT tmp = res[3*idx] + res[3*idx + 1];
    //     if(tmp == H[idx]){
    //         // printf("sumcheck success!\n");
    //         // printf("%d %d %d sumcheck success!\n", (int)i, (int)k, (int)idx);
    //     }else{
    //         printf("%d %d %d sumcheck failed!\n", (int)i, (int)k, (int)idx);
    //         // printf("%lu\n", H[idx]);  // 53222400
    //         // printf("%lu\n", tmp);  // 8355916800
    //     }
    // }
}

template<typename FieldT> 
__global__ void gpu_cal_abc(FieldT *abc, FieldT *res, FieldT *inv_two, size_t total_num){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < total_num){
        size_t idx_0 = idx + idx + idx;
        size_t idx_1 = idx + idx + idx + 1;
        size_t idx_2 = idx + idx + idx + 2;

        abc[idx_0] = res[idx_0];
        abc[idx_1] = res[idx_1] + res[idx_1] - (res[idx_0] + res[idx_0] + res[idx_0] + res[idx_2]) * inv_two[0];
        abc[idx_2] = (res[idx_0] + res[idx_2] - res[idx_1] - res[idx_1]) * inv_two[0];
    }

}

template<typename FieldT> 
__global__ void gpu_cal_new_H(FieldT *abc, FieldT *H, FieldT *rv, size_t r_idx, size_t total_num){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < total_num){
        size_t idx_0 = idx + idx + idx;
        size_t idx_1 = idx + idx + idx + 1;
        size_t idx_2 = idx + idx + idx + 2;
        FieldT r = rv[r_idx];
        H[idx] = abc[idx_0] + r * abc[idx_1] + r * r * abc[idx_2];
    }
}


template<typename FieldT> 
void gkr_verifier<FieldT>::check_u(FieldT *res, size_t i, size_t k){
    size_t total_num = bsz;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    if(total_num % thread_num != 0){
        block_num += 1;
    }
    gpu_check<<<block_num, thread_num>>>(H, res, i ,k, total_num);
    gpu_cal_abc<<<block_num, thread_num>>>(this->abc, res, this->inv_two, total_num);
    gpu_cal_new_H<<<block_num, thread_num>>>(this->abc, this->H, this->u, this->u_idx-1, total_num);
    // test0<<<1,1>>>(H);
}



/*  -----------------------------------------------------------      */



template<typename FieldT> 
void gkr_verifier<FieldT>::check_v(FieldT *res, size_t i, size_t k){
    size_t total_num = bsz;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    if(total_num % thread_num != 0){
        block_num += 1;
    }
    gpu_check_1<<<block_num, thread_num>>>(H, res, i ,k, total_num);
    gpu_cal_abc<<<block_num, thread_num>>>(this->abc, res, this->inv_two, total_num);
    gpu_cal_new_H<<<block_num, thread_num>>>(this->abc, this->H, this->v, this->v_idx-1, total_num);
    // test0_0<<<1,1>>>(H);
}


/*  -----------------------------------------------------------      */

template<typename FieldT> 
__global__ void gpu_set_next_H(FieldT *H,libstl::vector<FieldT> *V_u, libstl::vector<FieldT> *V_v, FieldT *alpha_beta, size_t total_num){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < total_num){
        H[idx] = alpha_beta[0] * (*V_u)[idx] + alpha_beta[1] * (*V_v)[idx];
    }
}



template<typename FieldT> 
void gkr_verifier<FieldT>::set_next_H(libstl::vector<FieldT> V_u, libstl::vector<FieldT> V_v){
    size_t total_num = bsz;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    if(total_num % thread_num != 0){
        block_num += 1;
    }

    gpu_set_next_H<<<block_num, thread_num>>>(H, V_u.gv, V_v.gv, alpha_beta, total_num);

    // test1<<<1,1>>>(V_u.gv);
    // test1<<<1,1>>>(V_v.gv);
    // test0_0<<<1,1>>>(H);

}


/*  -----------------------------------------------------------      */


template<typename FieldT> 
__global__ void gpu_cal_final_check(libstl::vector<FieldT> *res, libstl::vector<FieldT> *data, size_t logn, size_t n, size_t total_num, FieldT*r){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < total_num){
        size_t tid = threadIdx.x;
        size_t bid = blockIdx.x;
        size_t inner_idx = idx % n;
        size_t out_idx = idx / n;
        __shared__ FieldT smem[128];
        if(idx < total_num){
            smem[tid] = (*data)[idx];
            __syncthreads();
            int n_idx = 0;
            for(int offset = n >> 1;offset>0;offset>>=1){
                if(inner_idx < offset){
                    smem[tid] = (smem[tid + offset]-smem[tid])*r[n_idx] + smem[tid];
                    n_idx += 1;
                }
                __syncthreads();
            }
            if(inner_idx == 0){
                (*res)[out_idx] = smem[tid];
            }
        }
    }
}


template<typename FieldT> 
void gkr_verifier<FieldT>::final_check(libstl::vector<FieldT> data){
    size_t total_num = bsz * n;
    size_t thread_num = 128;
    size_t block_num = total_num / thread_num;
    if(total_num % thread_num != 0){
        block_num += 1;
    }

    libstl::vector<FieldT> res;
    new (&res) libstl::vector<scalar_t>(bsz);

    gpu_cal_final_check<<<block_num, thread_num>>>(res.gv, data.gv, logn, n, total_num, u);
    // test1<<<1,1>>>(res.gv);
    gpu_cal_final_check<<<block_num, thread_num>>>(res.gv, data.gv, logn, n, total_num, v);
    // test1<<<1,1>>>(res.gv);

    res.free();

}


/*  -----------------------------------------------------------      */



template<typename FieldT> 
void gkr_verifier<FieldT>::free(){
    cudaFree(one_u);
    one_u = nullptr;
    cudaFree(one_v);
    one_v = nullptr;
    cudaFree(alpha_beta);
    alpha_beta = nullptr;

    cudaFree(u);
    u = nullptr;
    cudaFree(v);
    v = nullptr;

    cudaFree(inv_two);
    inv_two = nullptr;

    cudaFree(abc);
    abc = nullptr;

    cudaFree(H);
    H = nullptr;
}





/*  -----------------------------------------------------------      */

