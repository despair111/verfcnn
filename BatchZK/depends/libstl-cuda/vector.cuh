#ifndef __STL_CUDA_VECTOR_CUH__
#define __STL_CUDA_VECTOR_CUH__

#include "memory.cuh"
#include <vector>

namespace libstl {

template<typename T>
class vector {
public:

    typedef T*         iterator;
    typedef const T*   const_iterator;
    typedef vector<T>  self_type;

    __host__ vector();

    __host__ vector(size_t n);

    __host__ __device__ size_t size() const;

    __device__ T& operator[](size_t n);

    __device__ const T& operator[](size_t n) const;

    __host__ void free();

    // __host__ ~vector();

    // __device__ vector(const self_type& x);

    // __device__ vector(const self_type& x, size_t gridSize, size_t blockSize);

    // __device__ vector(self_type&& x);

    // __device__ vector(const_iterator first, const_iterator last);

    // __device__ vector(const_iterator first, const_iterator last, size_t gridSize, size_t blockSize);

    // __host__ __device__ ~vector();

    // __device__ self_type& operator=(const self_type& x);

    // __device__ self_type& operator=(self_type&& x);

    // __device__ T& front();

    // __device__ const T& front() const;

    // __device__ T& back() ;

    // __device__ const T& back() const;

    // __device__ iterator begin();

    // __device__ const_iterator begin() const;

    // __device__ const_iterator cbegin() const;

    // __device__ iterator end();

    // __device__ const_iterator end() const;

    // __device__ const_iterator cend() const;

    // __device__ void resize(size_t n);

    // __device__ void resize(size_t n, const T& val);


public:
    T* _data;
    size_t _size;
    vector<T>* gv;
};


}

#include "vector.cu"

#endif