#include "conv_prover.cuh"


/*  -----------------------------------------------------------      */

template<typename FieldT> 
conv_prover<FieldT>::conv_prover(size_t c, size_t d, size_t N, size_t K, size_t u){
    this->c = c;
    this->d = d;
    this->N = N;
    this->K = K;
    this->u = u;

    logc = cal_power(c);
    logd = cal_power(d);
    logN = cal_power(N);
    logK = cal_power(K);

    cudaMalloc((void**)&rd, logd * sizeof(FieldT));

    new (&X) libstl::vector<FieldT>(N * c);
    new (&B_X) libstl::vector<FieldT>(N);
    new (&W) libstl::vector<FieldT>(K * c * d);
    new (&B_W) libstl::vector<FieldT>(K);

    X_c = (libstl::vector<FieldT> *)malloc(2 * sizeof(libstl::vector<FieldT>));
    W_c = (libstl::vector<FieldT> *)malloc(2 * sizeof(libstl::vector<FieldT>));
    for(int i=0;i<2;i++){
        new (&(X_c[i])) libstl::vector<FieldT>(c * N);
        new (&(W_c[i])) libstl::vector<FieldT>(c * K);
    }

    // new (&X_c_res) libstl::vector<FieldT>(c);
    // new (&W_c_res) libstl::vector<FieldT>(c);

    cudaMalloc((void**)&S_XW, 1 * sizeof(FieldT));

    new (&S_XW_value) libstl::vector<FieldT>(c);

    x_num = N * c;
    w_num = K * c * d;

}

/*  -----------------------------------------------------------      */

template<typename FieldT> 
__global__ void gpu_read_data(libstl::vector<FieldT> *dst, libstl::vector<FieldT> *src){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    (*dst)[idx] = (*src)[idx];
}


template<typename FieldT> 
void conv_prover<FieldT>::read_data(libstl::vector<FieldT> X, libstl::vector<FieldT> W, libstl::vector<FieldT> B){
    size_t total_num = N * c;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    gpu_read_data<<<block_num, thread_num>>>(this->X.gv, X.gv);

    total_num = K * c * d;
    thread_num = 32;
    block_num = total_num / thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    gpu_read_data<<<block_num, thread_num>>>(this->W.gv, W.gv);

    total_num = N;
    thread_num = 32;
    block_num = total_num / thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    gpu_read_data<<<block_num, thread_num>>>(this->B_X.gv, B.gv);

    total_num = K;
    thread_num = 32;
    block_num = total_num / thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    gpu_read_data<<<block_num, thread_num>>>(this->B_W.gv, B.gv);

}

/*  -----------------------------------------------------------      */

template<typename FieldT> 
__global__ void gpu_read_rd(FieldT *dst, FieldT *src){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    dst[idx] = src[idx];
}


template<typename FieldT> 
__global__ void gpu_updata_W(libstl::vector<FieldT> *W, FieldT *rd, size_t i, size_t total_num){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t offset = total_num;
    if(idx < offset){
        FieldT w0 = (*W)[idx];
        FieldT w1 = (*W)[idx + offset];
        FieldT r = rd[i];
        (*W)[idx] = (w1 - w0)*r + w0;
    }
}


template<typename FieldT> 
void conv_prover<FieldT>::get_rd(FieldT* rd){
    size_t total_num = logd;
    size_t thread_num = 32;
    size_t block_num = total_num/thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    gpu_read_rd<<<block_num, thread_num>>>(this->rd, rd);

    total_num = K * c * d / 2;
    for(int i=0;i<this->logd;i++){
        thread_num = 32;
        block_num = total_num / thread_num;
        if(block_num == 0){
            block_num = 1;
            thread_num = total_num;
        }
        gpu_updata_W<<<block_num, thread_num>>>(this->W.gv, this->rd, i, total_num);
        w_num >>= 1;
        total_num >>= 1;
    }
    // test0<<<1,1>>>(this->rd);
}


/*  -----------------------------------------------------------      */

template<typename FieldT> 
__global__ void gpu_mul_VBC(libstl::vector<FieldT> *V, libstl::vector<FieldT> *B, libstl::vector<FieldT> *C, size_t offset){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    (*C)[idx] = (*V)[idx] * (*B)[idx % offset];
}


// todo 这里的reduce还没有优化
template<typename FieldT> 
__global__ void gpu_cal_block_sum(libstl::vector<FieldT> *src, libstl::vector<FieldT> *dst, size_t total_num, size_t c, size_t offset){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t bid = blockIdx.x;
    size_t tid = threadIdx.x;
    size_t sum_num = total_num / c;
    size_t c_idx = idx / sum_num;
    size_t inner = idx % sum_num;

    const size_t BLOCK_SIZE = 128;
    __shared__ FieldT smem[BLOCK_SIZE];
    smem[tid] = (*src)[idx];
    __syncthreads();

    if(sum_num > BLOCK_SIZE){
        for(int i=BLOCK_SIZE >> 1;i>0;i>>=1){
            if(tid < i){
                smem[tid] = smem[tid] + smem[tid+i];
            }
            __syncthreads();
        }
        if(tid == 0){
            (*dst)[bid] = smem[tid];
        }
    }else{
        for(int i=sum_num >> 1;i>0;i>>=1){
            if(tid%sum_num < i){
                smem[tid] = smem[tid] + smem[tid+i];
            }
            __syncthreads();
        }
        if(tid%sum_num == 0){
            (*dst)[c_idx] = smem[tid];
        }
    }

}


template<typename FieldT> 
__global__ void gpu_sample_cal_sum(libstl::vector<FieldT> *src, libstl::vector<FieldT> *dst, size_t offset){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t start = idx * offset;
    FieldT res = FieldT::zero();
    for(int i=0;i<offset;i++){
        res = res + (*src)[start + i];
    }
    (*dst)[idx] = res;
}


template<typename FieldT> 
FieldT* conv_prover<FieldT>::cal_S_XW(){
    flag_x = 0;
    flag_w = 0;

    size_t total_num = c * N;
    size_t thread_num = 32;
    size_t block_num = total_num/thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    gpu_mul_VBC<<<block_num, thread_num>>>(X.gv, B_X.gv, X_c[flag_x].gv, N);

    total_num = c * K;
    thread_num = 32;
    block_num = total_num/thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    gpu_mul_VBC<<<block_num, thread_num>>>(W.gv, B_W.gv, W_c[flag_w].gv, K);

    // test1<<<1,1>>>(W.gv);
    // test1<<<1,1>>>(B_W.gv);

    // test1<<<1,1>>>(W_c[flag_w].gv);
    // test1<<<1,1>>>(X_c[flag_x].gv);

    // gpu_sample_cal_sum<<<1,c>>>(X_c[flag_x].gv, X_c[1-flag_x].gv, N);
    // gpu_sample_cal_sum<<<1,c>>>(W_c[flag_x].gv, W_c[1-flag_x].gv, K);

    // test1<<<1,1>>>(W_c[1-flag_w].gv);
    // test1<<<1,1>>>(X_c[1-flag_x].gv);
    // test1<<<1,1>>>(W.gv);
    // test1<<<1,1>>>(B_W.gv);

    total_num = N * c;
    while(1){
        thread_num = 128;
        block_num = total_num / thread_num;
        if(block_num == 0){
            block_num = 1;
            thread_num = total_num;
        }
        gpu_cal_block_sum<<<block_num, thread_num>>>(X_c[flag_x].gv, X_c[1-flag_x].gv, total_num, c, N);
        if(block_num <= c){
            break;
        }
        total_num /= thread_num;
        flag_x = 1 - flag_x;
    }

    total_num = K * c;
    // printf("K=%d\n", K);
    while(1){
        thread_num = 128;
        block_num = total_num / thread_num;
        if(block_num == 0){
            block_num = 1;
            thread_num = total_num;
        }
        gpu_cal_block_sum<<<block_num, thread_num>>>(W_c[flag_w].gv, W_c[1-flag_w].gv, total_num, c, K);
        if(block_num <= c){
            break;
        }
        total_num /= thread_num;
        flag_w = 1 - flag_w;
    }

    // test1<<<1,1>>>(W_c[1-flag_w].gv);
    // test1<<<1,1>>>(X_c[1-flag_x].gv);

    total_num = c;
    thread_num = 32;
    block_num = total_num / thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    cal_mul<<<block_num, thread_num>>>(S_XW_value.gv, W_c[1-flag_w].gv, X_c[1-flag_x].gv);
    // test1<<<1,1>>>(W_c[1-flag_w].gv);
    size_t sum_bytes;
    void* sum_storage = libstl::alg_sum(S_XW, S_XW_value, sum_bytes);
    libstl::alg_sum(S_XW, S_XW_value, sum_storage, sum_bytes);
    // test0<<<1,1>>>(S_XW);

    return S_XW;


}



/*  -----------------------------------------------------------      */

template<typename FieldT> 
void conv_prover<FieldT>::updata_X(FieldT *r){
    // printf("%d %d\n", x_num, w_num);
    size_t total_num = x_num >> 1;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    gpu_updata_W<<<block_num, thread_num>>>(this->X.gv, r, 0, total_num);
    x_num >>= 1;
}

template<typename FieldT> 
void conv_prover<FieldT>::updata_W(FieldT *r){
    size_t total_num = w_num >> 1;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    gpu_updata_W<<<block_num, thread_num>>>(this->W.gv, r, 0, total_num);
    w_num >>= 1;
}



/*  -----------------------------------------------------------      */


template<typename FieldT> 
void conv_prover<FieldT>::free(){
    X.free();  
    B_X.free();  
    W.free();  
    B_W.free();  

    for(int i=0;i<2;i++){
        X_c[i].free();
        W_c[i].free();
    } 

    S_XW_value.free();

    cudaFree(rd);
    rd = nullptr;
    cudaFree(S_XW);
    S_XW = nullptr;

}


/*  -----------------------------------------------------------      */

