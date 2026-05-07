#ifndef __STL_CUDA_UTILITY_CUH__
#define __STL_CUDA_UTILITY_CUH__

#include "type_traits.cuh"

namespace libstl {

template<typename T>
__device__ typename remove_reference<T>::type&& move(T&& arg) { return static_cast<typename remove_reference<T>::type&&>(arg); }

template<typename T> 
__device__ void swap (T& a, T& b) { T c(move(a)); a = move(b); b = move(c); }

template<typename T, size_t N> 
__device__ void swap(T (&a)[N], T (&b)[N]) { for (size_t i = 0; i < N; i++) swap(a[i], b[i]);}

template<typename T>
__device__ T&& forward(typename remove_reference<T>::type& arg) { return static_cast<T&&>(arg); }

template<typename T>
__device__ T&& forward(typename remove_reference<T>::type&& arg) { return static_cast<T&&>(arg); }

template<typename Func, typename ...Args>
__global__ void launch(const Func func, Args&&... args) { func(forward<Args>(args)...); }


}


#endif