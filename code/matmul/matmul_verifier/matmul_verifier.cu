#include "matmul_verifier.cuh"



/*  -----------------------------------------------------------      */

template<typename FieldT> 
matmul_verifier<FieldT>::matmul_verifier(size_t logm, size_t logk, size_t logn){
    this->logm = logm;
    this->logn = logn;
    this->logk = logk;

    m = 1 << logm;
    n = 1 << logn;
    k = 1 << logk;

    cudaMalloc((void**)&rn, logn * sizeof(FieldT));
    cudaMalloc((void**)&rm, (logm+1) * sizeof(FieldT));
    cudaMalloc((void**)&rk, logk * sizeof(FieldT));


}




/*  -----------------------------------------------------------      */


template<typename FieldT> 
__global__ void gen_random_value(FieldT* data, size_t num){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    data[idx] = FieldT::from(num);
}


template<typename FieldT> 
void matmul_verifier<FieldT>::gen_random_rmrn(){
    gen_random_value<<<1, logn>>>(rn, 1);
    if(logm != 0){
        gen_random_value<<<1, logm>>>(rm, 1);
    }
}


/*  -----------------------------------------------------------      */

template<typename FieldT> 
void matmul_verifier<FieldT>::free(){
    cudaFree(rn);
    rn = nullptr;

    cudaFree(rm);
    rm = nullptr;

    cudaFree(rk);
    rk = nullptr;
}


/*  -----------------------------------------------------------      */


