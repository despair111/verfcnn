#ifndef __STL_CUDA_ALGORITHM_CU__
#define __STL_CUDA_ALGORITHM_CU__

#include "vector.cuh"
namespace libstl {

template<typename T>
void* alg_sum(T* sum, libstl::vector<T>& v, size_t& bytes){
    size_t   num_items = v.size();
    void     *storage = NULL;
    cub::DeviceReduce::Sum(storage, bytes, v._data, sum, num_items);
    cudaMalloc(&storage, bytes);
    return storage;
}

template<typename T>
void alg_sum(T* sum, libstl::vector<T>& v, void* storage, size_t bytes){
    size_t   num_items = v.size();
    cub::DeviceReduce::Sum(storage, bytes, v._data, sum, num_items);
}

template<typename T>
void alg_sum(T* sum, libstl::vector<T>& v, void* storage, size_t bytes, cudaStream_t stream){
    size_t   num_items = v.size();
    cub::DeviceReduce::Sum(storage, bytes, v._data, sum, num_items, stream);
}

template<typename T>
void* alg_sum(T* sum, libstl::vector<T>& v, size_t& bytes, size_t len, size_t offset){
    size_t   num_items = len;
    void     *storage = NULL;
    cub::DeviceReduce::Sum(storage, bytes, v._data+offset, sum, num_items);
    cudaMalloc(&storage, bytes);
    return storage;
}

template<typename T>
void alg_sum(T* sum, libstl::vector<T>& v, void* storage, size_t bytes, size_t len, size_t offset){
    size_t   num_items = len;
    cub::DeviceReduce::Sum(storage, bytes, v._data+offset, sum, num_items);
}

template<typename T>
void* alg_sum(T* sum, libstl::vector<T>& v, size_t& bytes, size_t len, size_t offset, cudaStream_t stream){
    size_t   num_items = len;
    void     *storage = NULL;
    cub::DeviceReduce::Sum(storage, bytes, v._data+offset, sum, num_items, stream);
    cudaMalloc(&storage, bytes);
    return storage;
}

template<typename T>
void alg_sum(T* sum, libstl::vector<T>& v, void* storage, size_t bytes, size_t len, size_t offset, cudaStream_t stream){
    size_t   num_items = len;
    cub::DeviceReduce::Sum(storage, bytes, v._data+offset, sum, num_items, stream);
}

template<typename T>
void* seg_sum(T* sum, libstl::vector<T>& v, size_t& bytes, size_t num_segments, size_t *d_offsets_it){
    void     *storage = NULL;
    cub::DeviceSegmentedReduce::Sum(storage, bytes, v._data, sum, num_segments, d_offsets_it, d_offsets_it + 1);
    cudaMalloc(&storage, bytes);
    return storage;
}

template<typename T>
void seg_sum(T* sum, libstl::vector<T>& v, void* storage, size_t bytes, size_t num_segments, size_t *d_offsets_it){
    cub::DeviceSegmentedReduce::Sum(storage, bytes, v._data, sum, num_segments, d_offsets_it, d_offsets_it + 1);
}


template<typename T>
void* alg_spmv(libstl::vector<T>& d_vector_y, libstl::vector<T>& d_vector_x, libstl::vector<T>& d_values, int *d_row_offsets, int *d_column_indices, int num_rows, int num_cols, int num_nonzeros, size_t& bytes){
    void     *storage = NULL;
    cub::DeviceSpmv::CsrMV(storage, bytes, d_values._data,
    d_row_offsets, d_column_indices, d_vector_x._data, d_vector_y._data,
    num_rows, num_cols, num_nonzeros);
    cudaMalloc(&storage, bytes);
    return storage;
}

template<typename T>
void alg_spmv(libstl::vector<T>& d_vector_y, libstl::vector<T>& d_vector_x, libstl::vector<T>& d_values, int *d_row_offsets, int *d_column_indices, int num_rows, int num_cols, int num_nonzeros, void* storage, size_t bytes){
    cub::DeviceSpmv::CsrMV(storage, bytes, d_values._data,
    d_row_offsets, d_column_indices, d_vector_x._data, d_vector_y._data,
    num_rows, num_cols, num_nonzeros);
}

template<typename T>
void* alg_spmv(libstl::vector<T>& d_vector_y, libstl::vector<T>& d_vector_x, libstl::vector<T>& d_values, int *d_row_offsets, int *d_column_indices, int num_rows, int num_cols, int num_nonzeros, size_t& bytes, cudaStream_t *stream){
    void     *storage = NULL;
    cub::DeviceSpmv::CsrMV(storage, bytes, d_values._data,
    d_row_offsets, d_column_indices, d_vector_x._data, d_vector_y._data,
    num_rows, num_cols, num_nonzeros, *stream);
    cudaMalloc(&storage, bytes);
    return storage;
}

template<typename T>
void alg_spmv(libstl::vector<T>& d_vector_y, libstl::vector<T>& d_vector_x, libstl::vector<T>& d_values, int *d_row_offsets, int *d_column_indices, int num_rows, int num_cols, int num_nonzeros, void* storage, size_t bytes, cudaStream_t *stream){
    cub::DeviceSpmv::CsrMV(storage, bytes, d_values._data,
    d_row_offsets, d_column_indices, d_vector_x._data, d_vector_y._data,
    num_rows, num_cols, num_nonzeros, *stream);
}

}

#endif