#include "item.cuh"

template<typename FieldT> 
__global__ void gpu_read_item_data(libstl::vector<FieldT> *dst, libstl::vector<FieldT> *source){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    (*dst)[tid] = (*source)[tid];
}

template<typename FieldT> 
Item<FieldT>::Item(size_t exp, size_t n){
    this->exp = exp;
    this->num = pow(2, n);
    this->data = new libstl::vector<FieldT>[exp];
    size_t i = 0;
    size_t thread_num = 32;
    size_t block_num = num / thread_num;
    // for(i=0;i<exp;i++){
    //     new (&this->data[i]) libstl::vector<FieldT>(num);
    // }
}

template<typename FieldT> 
void Item<FieldT>::read_data(size_t exp, size_t n, cpu_mem **new_data){
    for(size_t i=0;i<exp;i++){
        cudaMemcpyAsync(data[i]._data, new_data[i], num * sizeof(cpu_mem), cudaMemcpyHostToDevice);
    }

}


template<typename FieldT> 
void Item<FieldT>::read_data(size_t exp, size_t n, cpu_mem **new_data, cudaStream_t stream){
    for(size_t i=0;i<exp;i++){
        cudaMemcpyAsync(data[i]._data, new_data[i], num * sizeof(cpu_mem), cudaMemcpyHostToDevice, stream);
    }

}

template<typename FieldT> 
void Item<FieldT>::read_data(libstl::vector<FieldT> *new_data){
    // size_t total_num = num;
    // size_t thread_num = 32;
    // size_t block_num = total_num / thread_num;
    // for(size_t i=0;i<exp;i++){
    //     gpu_read_item_data<<<block_num, thread_num>>>(data[i].gv, new_data[i].gv);
    // }
    data = new_data;

}

template<typename FieldT> 
void Item<FieldT>::read_data(libstl::vector<FieldT> *new_data, cudaStream_t stream){
    size_t total_num = num;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    for(size_t i=0;i<exp;i++){
        gpu_read_item_data<<<block_num, thread_num, 0, stream>>>(data[i].gv, new_data[i].gv);
    }

}
