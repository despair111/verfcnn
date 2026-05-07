#include "pipeline_sumcheck_verifier.cuh"


/*  -----------------------------------------------------------      */


template<typename FieldT> 
pipeline_sumcheck_verifier<FieldT>::pipeline_sumcheck_verifier(size_t logn){
    this->logn = logn;
    this->n = 1 << logn;

    cudaMalloc((void**)&this->H, 1 * sizeof(FieldT));
    cudaMalloc((void**)&one_rv, logn * sizeof(FieldT));

}








/*  -----------------------------------------------------------      */



template<typename FieldT> 
__global__ void gpu_read_one_data(FieldT *dst, FieldT *src){
    dst[0] = src[0];
}

template<typename FieldT> 
void pipeline_sumcheck_verifier<FieldT>::read_H(FieldT *H){
    gpu_read_one_data<<<1,1>>>(this->H, H);
}

template<typename FieldT> 
__global__ void gpu_read_one_data_ano(FieldT *dst, libstl::vector<FieldT> *src){
    dst[0] = (*src)[0];
}

template<typename FieldT> 
void pipeline_sumcheck_verifier<FieldT>::read_H(libstl::vector<FieldT> H){
    gpu_read_one_data_ano<<<1,1>>>(this->H, H.gv);
}



/*  -----------------------------------------------------------      */

template<typename FieldT> 
__global__ void gpu_gen_pipe_one_rv(FieldT *rv, size_t num){
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    rv[idx] = FieldT::from(num);
}


template<typename FieldT> 
FieldT *pipeline_sumcheck_verifier<FieldT>::gen_pipeline_rv(){
    gpu_gen_pipe_one_rv<<<1,logn>>>(one_rv, 2);
    return one_rv;
}   



/*  -----------------------------------------------------------      */