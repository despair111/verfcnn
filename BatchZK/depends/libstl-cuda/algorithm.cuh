#ifndef __STL_CUDA_ALGORITHM_CUH__
#define __STL_CUDA_ALGORITHM_CUH__

#include "vector.cuh"
#include <cub/cub.cuh>
#include <stdio.h>

namespace libstl {

template<typename T>
void* alg_sum(T* sum, libstl::vector<T>* v, size_t& bytes);

template<typename T>
void alg_sum(T* sum, libstl::vector<T>* v, void* storage, size_t bytes);

template<typename T>
void alg_sum(T* sum, libstl::vector<T>* v, void* storage, size_t bytes, cudaStream_t stream);

template<typename T>
void* alg_sum(T* sum, libstl::vector<T>* v, size_t& bytes, size_t len, size_t offset, cudaStream_t stream);

template<typename T>
void alg_sum(T* sum, libstl::vector<T>* v, void* storage, size_t bytes, size_t len, size_t offset, cudaStream_t stream);

template<typename T>
void* seg_sum(T* sum, libstl::vector<T>* v, size_t& bytes, size_t num_segments, size_t *d_offsets_it);

template<typename T>
void seg_sum(T* sum, libstl::vector<T>& v, void* storage, size_t bytes, size_t num_segments, size_t *d_offsets_it);

template<typename T>
void alg_spmv(libstl::vector<T>& d_vector_y, libstl::vector<T>& d_vector_x, libstl::vector<T>& d_values, int *d_row_offsets, int *d_column_indices, int num_rows, int num_cols, int num_nonzeros, void* storage, size_t bytes);

template<typename T>
void* alg_spmv(libstl::vector<T>& d_vector_y, libstl::vector<T>& d_vector_x, libstl::vector<T>& d_values, int *d_row_offsets, int *d_column_indices, int num_rows, int num_cols, int num_nonzeros, size_t& bytes);

template<typename T>
void alg_spmv(libstl::vector<T>& d_vector_y, libstl::vector<T>& d_vector_x, libstl::vector<T>& d_values, int *d_row_offsets, int *d_column_indices, int num_rows, int num_cols, int num_nonzeros, void* storage, size_t bytes, cudaStream_t *stream);

template<typename T>
void* alg_spmv(libstl::vector<T>& d_vector_y, libstl::vector<T>& d_vector_x, libstl::vector<T>& d_values, int *d_row_offsets, int *d_column_indices, int num_rows, int num_cols, int num_nonzeros, size_t& bytes, cudaStream_t *stream);

}

#endif

#include "algorithm.cu"


