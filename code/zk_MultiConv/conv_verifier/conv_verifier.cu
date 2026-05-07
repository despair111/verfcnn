#include "conv_verifier.cuh"


/*  -----------------------------------------------------------      */

template<typename FieldT> 
conv_verifier<FieldT>::conv_verifier(size_t c, size_t d, size_t N, size_t K, size_t u){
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

    cudaMalloc((void**)&S_XW, 1 * sizeof(FieldT));
}


/*  -----------------------------------------------------------      */
template<typename FieldT> 
__global__ void gpu_gen_rd(FieldT *rd){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    rd[idx] = FieldT::from(2);
    // rd[idx] = FieldT::from(1);
}


template<typename FieldT> 
FieldT* conv_verifier<FieldT>::gen_rd(){
    size_t total_num = logd;
    size_t thread_num = 32;
    size_t block_num = total_num/thread_num;
    if(block_num == 0){
        block_num = 1;
        thread_num = total_num;
    }
    gpu_gen_rd<<<block_num, thread_num>>>(rd);
    return rd;

}

/*  -----------------------------------------------------------      */

template<typename FieldT> 
__global__ void gpu_read_S_XW(FieldT *dst, FieldT *src){
    dst[0] = src[0];
}


template<typename FieldT> 
void conv_verifier<FieldT>::get_S_XW(FieldT *S_XW){
    gpu_read_S_XW<<<1,1>>>(this->S_XW, S_XW);
}


/*  -----------------------------------------------------------      */

template<typename FieldT> 
void conv_verifier<FieldT>::free(){
    cudaFree(rd);
    rd = nullptr;
    cudaFree(S_XW);
    S_XW = nullptr;
}



/*  -----------------------------------------------------------      */

