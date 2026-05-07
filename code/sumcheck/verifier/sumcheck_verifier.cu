#include "sumcheck_verifier.cuh"


template<typename FieldT> 
__global__ void cal_inv_2(FieldT *data){
    FieldT two = FieldT::from(2);
    data[0] = FieldT::inverse(two);
    // printf("%lu\n", two);
    // printf("%lu\n", data[0]);
    // printf("%lu\n", FieldT::inverse(data[0]));
}

template<typename FieldT> 
sumcheck_verifier<FieldT>::sumcheck_verifier(size_t logn, size_t u){
    this->logn = logn;
    this->u = u;
    this->n = 1 << logn;
    this->idx = 0;

    cudaMalloc((void**)&this->H, 1 * sizeof(FieldT));

    this->random_value = (FieldT **)malloc(logn * sizeof(FieldT *));
    for(int i=0;i<logn;i++){
        cudaMalloc((void**)&(this->random_value[i]), 1 * sizeof(FieldT));
    }

    cudaMalloc((void**)&(this->gpu_random_value), logn * sizeof(FieldT));

    new (&(this->V)) libstl::vector<FieldT>(this->n);
    new (&(this->B)) libstl::vector<FieldT>(this->n);

    // new (&(this->data)) libstl::vector<FieldT>(this->n);
    cudaMalloc((void**)&(this->Br), 1 * sizeof(FieldT));

    cudaMalloc((void**)&(this->abc), 3 * sizeof(FieldT));
    cudaMalloc((void**)&(this->inv_two), 1 * sizeof(FieldT));

    cal_inv_2<<<1,1>>>(this->inv_two);

    cudaMalloc((void**)&(this->res), 1 * sizeof(FieldT));

}

/*  -----------------------------------------------------------      */
template<typename FieldT> 
void sumcheck_verifier<FieldT>::set_idx(){
    this->idx = 0;
}

/*  -----------------------------------------------------------      */

template<typename FieldT> 
__global__ void gpu_read_one_data(FieldT *dst, FieldT *src){
    dst[0] = src[0];
}

template<typename FieldT> 
void sumcheck_verifier<FieldT>::read_H(FieldT *H){
    gpu_read_one_data<<<1,1>>>(this->H, H);
    // test0<<<1,1>>>(this->H);
}

template<typename FieldT> 
__global__ void gpu_read_one_data_ano(FieldT *dst, libstl::vector<FieldT> *src){
    dst[0] = (*src)[0];
}

template<typename FieldT> 
void sumcheck_verifier<FieldT>::read_H(libstl::vector<FieldT> H){
    gpu_read_one_data_ano<<<1,1>>>(this->H, H.gv);
}

/*  -----------------------------------------------------------      */


template<typename FieldT> 
__global__ void gpu_read_data(libstl::vector<FieldT>* dst, libstl::vector<FieldT>* src){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    (*dst)[tid] = (*src)[tid];
}


template<typename FieldT> 
void sumcheck_verifier<FieldT>::read_VB(libstl::vector<FieldT> V, libstl::vector<FieldT> B, size_t num){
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
    // test1<<<1,1>>>(this->V.gv);
    // test1<<<1,1>>>(this->B.gv);
}


/*  -----------------------------------------------------------      */
template<typename FieldT> 
__global__ void init_FieldT_idx(FieldT *data, size_t idx, uint32_t num){
    // size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    // data[tid] = FieldT::zero();
    data[idx] = FieldT::from(num);
}


template<typename FieldT> 
FieldT* sumcheck_verifier<FieldT>::gen_random_value(){
    init_FieldT<<<1,1>>>(this->random_value[this->idx], 2);
    init_FieldT_idx<<<1,1>>>(this->gpu_random_value, this->idx, 2);
    size_t pre_idx = this->idx;
    this->idx += 1;
    return this->random_value[pre_idx];
}



/*  -----------------------------------------------------------      */


template<typename FieldT> 
__global__ void gpu_check(FieldT *H, FieldT *res, size_t idx){
    // FieldT tmp = res[0] + res[1];
    // // printf("%lu\n", res[0]);
    // // printf("%lu\n", res[1]);
    // // printf("%lu\n", res[0] + res[1]);
    // if(H[0] == tmp){
    //     if(idx == 1){
    //         printf("---------------------------------\n");
    //     }
    //     printf("%d sumcheck success\n", idx);
    // }else{
    //     if(idx == 1){
    //         printf("---------------------------------\n");
    //     }
    //     printf("%d sumcheck failed\n", idx);
    //     printf("%lu\n", H[0]);
    //     printf("%lu\n", tmp);
    // }
}


template<typename FieldT> 
__global__ void gpu_cal_abc(FieldT *abc, FieldT *res, FieldT *inv_two){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx == 0){   // c
        abc[idx] = res[0];
    }else if(idx==1){   // b
        abc[idx] = res[1] + res[1] - (res[0] + res[0] + res[0] + res[2]) * inv_two[0];
    }else{  // a
        abc[idx] = (res[0] + res[2] - res[1] - res[1]) * inv_two[0];
    }
}


template<typename FieldT> 
__global__ void gpu_cal_new_H(FieldT *abc, FieldT *H, FieldT *rv){
    H[0] = abc[0] + rv[0] * abc[1] + rv[0] * rv[0] * abc[2];
}



template<typename FieldT> 
void sumcheck_verifier<FieldT>::check(FieldT *res){
    gpu_check<<<1,1>>>(this->H, res, this->idx);
    gpu_cal_abc<<<1,3>>>(this->abc, res, this->inv_two);
    gpu_cal_new_H<<<1,1>>>(this->abc, this->H, random_value[this->idx-1]);
    // printf("%d\n", this->idx);

    // if(this->idx == this->logn){
    //     final_check();
    // }
}


/*  -----------------------------------------------------------      */

// template<typename FieldT> 
// __global__ void gpu_sample_cal_B(libstl::vector<FieldT> *B, FieldT *gpu_random_value, libstl::vector<FieldT> *data, size_t logn){
//     size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
//     FieldT res = (*B)[idx];
//     int b = idx;
//     for(size_t i=0;i<logn;i++){
//         int tmp = b % 2;
//         if(tmp == 0){
//             res = res * (FieldT::one() - gpu_random_value[logn-i-1]);
//         }else{
//             res = res * gpu_random_value[logn-i-1];
//         }

//         b /= 2;
//     }
//     (*data)[idx] = res;

// }


// template<typename FieldT> 
// void sumcheck_verifier<FieldT>::final_check(){
//     // test0<<<1,1>>>(this->H);
//     // commit可以check V(r)的值

//     // 计算B(r)
//     // for(int i=0;i<this->logn;i++){
//     //     test0<<<1,1>>>(random_value[i]);
//     // }


//     size_t total_num = 1 << this->logn;
//     size_t thread_num = 32;
//     size_t block_num = total_num / thread_num;
//     if(block_num == 0){
//         block_num = 1;
//         thread_num = total_num;
//     }
//     gpu_sample_cal_B<<<block_num, thread_num>>>(this->B.gv, this->gpu_random_value, this->data.gv, this->logn);
//     size_t sum_bytes;
//     void* sum_storage = libstl::alg_sum(Br, this->data, sum_bytes);
//     libstl::alg_sum(Br, this->data, sum_storage, sum_bytes);
//     test0<<<1,1>>>(Br);


// }

__global__ void init_size_idx(size_t *data, size_t idx, uint32_t num){
    data[idx] = num;
}

template<typename FieldT> 
__global__ void gpu_cal_Br(size_t *E, size_t *start, libstl::vector<FieldT> *B, FieldT *gpu_random_value, libstl::vector<FieldT> *data, size_t logn){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    __shared__ FieldT smem[32];
    __shared__ FieldT smem_rv[32];
    smem[idx] = (*B)[1 << idx];
    smem_rv[idx] = gpu_random_value[idx];
    __syncthreads();

    if(idx >= data->size()) return;

    size_t e = E[idx];
    size_t s = start[idx];
    size_t a = 1;
    FieldT res = FieldT::one();
    for(size_t i=0;i<logn;i++){
        size_t d = logn - i - 1;
        if(d == e){
            res = res * (FieldT::one() - smem_rv[i]);
        }else if(d > e){
            // res = res * (FieldT::one() - gpu_random_value[i] + gpu_random_value[i] * (*B)[1 << i]);
            res = res * (FieldT::one() - smem_rv[i] + smem_rv[i] * smem[i]);
        }else{
            size_t bi = (s >> i) & 1;
            if(bi == 0){
                res = res * (FieldT::one() - smem_rv[i]);
            }else{
                // res = res * gpu_random_value[i] * (*B)[1 << i];
                res = res * smem_rv[i] * smem[i];
            }
        }
    }
    (*data)[idx] = res;

}


template<typename FieldT> 
__global__ void gpu_cal_Br_shuffle_1(size_t *E, size_t *start, libstl::vector<FieldT> *B, FieldT *gpu_random_value, libstl::vector<FieldT> *data, size_t logn){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    __shared__ FieldT smem[32];
    __shared__ FieldT smem_rv[32];
    smem[idx] = (*B)[1 << idx];
    smem_rv[idx] = gpu_random_value[idx];
    __syncthreads();

    if(idx >= data->size()) return;
    
    size_t e = E[idx];
    size_t s = start[idx];
    size_t a = 1;
    FieldT res = FieldT::one();
    for(int i=0;i<logn;i++){
        int tmp_i = i + idx;
        tmp_i %= logn;

        int d = logn - tmp_i - 1;
        if(d == e){
            // res = res * (FieldT::one() - smem_rv[tmp_i]);
            res = res * (FieldT::one() - smem_rv[tmp_i] + smem_rv[tmp_i] * smem[tmp_i]);
        }else if(d > e){
            res = res * (FieldT::one() - smem_rv[tmp_i] + smem_rv[tmp_i] * smem[tmp_i]);
        }else{
            size_t bi = (s >> tmp_i) & 1;
            if(bi == 0){
                res = res * (FieldT::one() - smem_rv[tmp_i]);
            }else{
                res = res * smem_rv[tmp_i] * smem[tmp_i];
            }
        }
    }
    (*data)[idx] = res;

}

template<typename FieldT> 
__global__ void gpu_cal_Br_shuffle(size_t *E, size_t *start, libstl::vector<FieldT> *B, FieldT *gpu_random_value, libstl::vector<FieldT> *data, size_t logn){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    __shared__ FieldT smem[32];
    __shared__ FieldT smem_rv[32];
    smem[idx] = (*B)[1 << idx];
    smem_rv[idx] = gpu_random_value[idx];
    __syncthreads();

    if(idx >= data->size()) return;
    
    size_t e = E[idx];
    size_t s = start[idx];
    size_t a = 1;
    FieldT res = FieldT::one();
    for(int i=0;i<logn;i++){
        int tmp_i = i + idx;
        tmp_i %= logn;

        int d = logn - tmp_i - 1;
        if(d == e){
            res = res * (FieldT::one() - smem_rv[tmp_i]);
            // res = res * (FieldT::one() - smem_rv[tmp_i] + smem_rv[tmp_i] * smem[tmp_i]);
        }else if(d > e){
            res = res * (FieldT::one() - smem_rv[tmp_i] + smem_rv[tmp_i] * smem[tmp_i]);
        }else{
            size_t bi = (s >> tmp_i) & 1;
            if(bi == 0){
                res = res * (FieldT::one() - smem_rv[tmp_i]);
            }else{
                res = res * smem_rv[tmp_i] * smem[tmp_i];
            }
        }
    }
    (*data)[idx] = res;

}


template<typename FieldT> 
__global__ void gpu_final_check(FieldT *H, FieldT *A, libstl::vector<FieldT> *B){
    // printf("%lu\n", H[0]);
    // printf("%lu\n", A[0]);
    // printf("%lu\n", (*B)[0]);
    // FieldT tmp = A[0];
    // tmp = tmp * (*B)[0];
    // printf("%lu\n", A[0] * (*B)[0]);
    // if(H[0] == A[0] * (*B)[0]){
    //     printf("final check success\n");
    // }else{
    //     printf("final check failed\n");
    //     // printf("%lu\n", H[0]);
    //     // printf("%lu\n", A[0]);
    //     // printf("%lu\n", (*B)[0]);
    //     // printf("%lu\n", A[0] * (*B)[0]);
    // }
}

template<typename FieldT> 
void sumcheck_verifier<FieldT>::final_check(libstl::vector<FieldT> y){
    // test0<<<1,1>>>(this->H);
    // commit可以check V(r)的值

    // 计算B(r)
    size_t total_num = this->n >> 1;
    size_t tmp_u = this->u;
    // size_t *E;
    // size_t *start;
    // E = (size_t *)malloc(this->logn * sizeof(size_t));
    // start = (size_t *)malloc(this->logn * sizeof(size_t));
    size_t *E;
    size_t *start;
    cudaMalloc((void**)&E, this->logn * sizeof(size_t));
    cudaMalloc((void**)&start, this->logn * sizeof(size_t));

    size_t s = 0;
    size_t count = 0;
    for(int i=0;i<this->logn;i++){
        size_t one_bit = tmp_u / total_num;
        if(one_bit == 1){
            // E[count] = i;
            // start[count] = s;
            // init_FieldT_idx<<<1,1>>>(E, count, i);
            // init_FieldT_idx<<<1,1>>>(start, count, s);
            init_size_idx<<<1,1>>>(E, count, i);
            init_size_idx<<<1,1>>>(start, count, s);
            s += total_num;
            count += 1;
        }
        tmp_u %= total_num;
        total_num >>= 1;
    }

    size_t flag = 0;
    if(this->u == this->n){
        count = 1;
        init_size_idx<<<1,1>>>(E, 0, 0);
        init_size_idx<<<1,1>>>(start, 0, this->n-1);
        flag = 1;
    }
    // test0<<<1,1>>>(E);
    // test0<<<1,1>>>(start);
    // printf("count=%d\n", count);
    new (&(this->data)) libstl::vector<FieldT>(count);

    if(flag == 0){
        gpu_cal_Br_shuffle<<<1,this->logn>>>(E, start, this->B.gv, this->gpu_random_value, this->data.gv, this->logn);
    }else{
        gpu_cal_Br_shuffle_1<<<1,this->logn>>>(E, start, this->B.gv, this->gpu_random_value, this->data.gv, this->logn);
    }
    // test1<<<1,1>>>(this->data.gv);
    size_t sum_bytes;
    void* sum_storage = libstl::alg_sum(Br, this->data, sum_bytes);
    libstl::alg_sum(Br, this->data, sum_storage, sum_bytes);
    // test0<<<1,1>>>(H);
    // test0<<<1,1>>>(Br);
    // test1<<<1,1>>>(y.gv);
    gpu_final_check<<<1,1>>>(H, Br, y.gv);



}





/*  -----------------------------------------------------------      */

template<typename FieldT> 
__global__ void gpu_final_check_1(FieldT *H, libstl::vector<FieldT> *A, libstl::vector<FieldT> *B){
    // if(H[0] == (*A)[0] * (*B)[0]){
    //     printf("final check success\n");
    // }else{
    //     printf("final check failed\n");
    // }
}


template<typename FieldT> 
void sumcheck_verifier<FieldT>::final_check_1(libstl::vector<FieldT> x, libstl::vector<FieldT> y){
    gpu_final_check_1<<<1,1>>>(H, x.gv, y.gv);
}



/*  -----------------------------------------------------------      */



template<typename FieldT> 
void sumcheck_verifier<FieldT>::free(){
    cudaFree(H);
    H = nullptr;
    cudaFree(gpu_random_value);
    gpu_random_value = nullptr;

    for(int i=0;i<logn;i++){
        cudaFree(random_value[i]);
        random_value[i] = nullptr;
    }

    V.free();
    B.free();
    data.free();

    cudaFree(Br);
    cudaFree(inv_two);
    cudaFree(abc);
    cudaFree(res);
}   


/*  -----------------------------------------------------------      */

/*                             一维sumcheck                          */

/*  -----------------------------------------------------------      */


template<typename FieldT> 
void sumcheck_verifier_one<FieldT>::set_idx(){
    this->idx = 0;
}



template<typename FieldT> 
sumcheck_verifier_one<FieldT>::sumcheck_verifier_one(size_t logn){
    this->logn = logn;
    n = 1 << logn;

    this->idx = 0;

    cudaMalloc((void**)&this->H, 1 * sizeof(FieldT));

    new (&(this->data)) libstl::vector<FieldT>(this->n);

    this->random_value = (FieldT **)malloc(logn * sizeof(FieldT *));
    for(int i=0;i<logn;i++){
        cudaMalloc((void**)&(this->random_value[i]), 1 * sizeof(FieldT));
    }

    cudaMalloc((void**)&(this->gpu_random_value), logn * sizeof(FieldT));

    cudaMalloc((void**)&(this->abc), 2 * sizeof(FieldT));


}




/*  -----------------------------------------------------------      */


// template<typename FieldT> 
// __global__ void gpu_read_one_data(FieldT *dst, FieldT *src){
//     dst[0] = src[0];
// }

template<typename FieldT> 
void sumcheck_verifier_one<FieldT>::read_H(FieldT *H){
    gpu_read_one_data<<<1,1>>>(this->H, H);
    // test0<<<1,1>>>(this->H);
}

// template<typename FieldT> 
// __global__ void gpu_read_one_data_ano(FieldT *dst, libstl::vector<FieldT> *src){
//     dst[0] = (*src)[0];
// }

template<typename FieldT> 
void sumcheck_verifier_one<FieldT>::read_H(libstl::vector<FieldT> H){
    gpu_read_one_data_ano<<<1,1>>>(this->H, H.gv);
}

/*  -----------------------------------------------------------      */



template<typename FieldT> 
void sumcheck_verifier_one<FieldT>::read_V(libstl::vector<FieldT> V, size_t num){
    size_t total_num = num;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    gpu_read_data<<<block_num, thread_num>>>(this->data.gv, V.gv);
    // test1<<<1,1>>>(this->data.gv);
}


/*  -----------------------------------------------------------      */

template<typename FieldT> 
FieldT* sumcheck_verifier_one<FieldT>::gen_random_value(){
    init_FieldT<<<1,1>>>(this->random_value[this->idx], 2);
    init_FieldT_idx<<<1,1>>>(this->gpu_random_value, this->idx, 2);
    size_t pre_idx = this->idx;
    this->idx += 1;
    return this->random_value[pre_idx];
}



/*  -----------------------------------------------------------      */

template<typename FieldT> 
__global__ void gpu_cal_abc_one(FieldT *abc, FieldT *res){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx == 0){   // b
        abc[idx] = res[0];
    }else{  // a
        abc[idx] = res[1] - res[0];
    }
}


template<typename FieldT> 
__global__ void gpu_cal_new_H_one(FieldT *abc, FieldT *H, FieldT *rv){
    H[0] = abc[0] + rv[0] * abc[1];
}


template<typename FieldT> 
void sumcheck_verifier_one<FieldT>::check(FieldT *res){
    gpu_check<<<1,1>>>(this->H, res, this->idx);
    gpu_cal_abc_one<<<1,2>>>(this->abc, res);
    gpu_cal_new_H_one<<<1,1>>>(this->abc, this->H, random_value[this->idx-1]);

}


/*  -----------------------------------------------------------      */
template<typename FieldT> 
__global__ void gpu_final_check_one(FieldT *H, libstl::vector<FieldT> *y){
    // if(H[0] == (*y)[0]){
    //     printf("one-dim sumcheck success!\n");
    // }else{
    //     printf("one-dim sumcheck failed!\n");
    // }
}


template<typename FieldT> 
void sumcheck_verifier_one<FieldT>::final_check(libstl::vector<FieldT> y){
    gpu_final_check_one<<<1,1>>>(H, y.gv);
}



/*  -----------------------------------------------------------      */

template<typename FieldT> 
void sumcheck_verifier_one<FieldT>::free(){
    data.free();
    cudaFree(H);
    H = nullptr;
    cudaFree(gpu_random_value);
    gpu_random_value = nullptr;
    cudaFree(abc);
    abc = nullptr;
    for(int i=0;i<logn;i++){
        cudaFree(random_value[i]);
        random_value[i] = nullptr;
    }
}


/*  -----------------------------------------------------------      */

