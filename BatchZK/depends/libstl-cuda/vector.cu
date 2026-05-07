#ifndef __STL_CUDA_VECTOR_CU__
#define __STL_CUDA_VECTOR_CU__

#include "utility.cuh"

namespace libstl {

template<typename T>
vector<T>::vector() : _size(0), _data(nullptr), gv(nullptr){
}

template<typename T>
__global__ void init_gv(libstl::vector<T>* gv, T* data, size_t size){
    gv->_data = data;
    gv->_size = size;
    gv->gv = nullptr;
}

template<typename T>
vector<T>::vector(size_t n)
{
    _size = n;
    if(cudaMalloc((void**)&_data, n * sizeof(T)) != cudaSuccess) printf("vector malloc error!\n");
    if(cudaMalloc((void**)&gv, sizeof(libstl::vector<T>)) != cudaSuccess) printf("vector malloc error!\n");
    init_gv<<<1, 1>>>(gv, _data, n);
}

template<typename T>
__host__ __device__ size_t vector<T>::size() const
{
    return _size;
}


template<typename T>
__host__ void vector<T>::free()
{
    if (_data != nullptr) {
        cudaFree(_data);
        _data = nullptr;
    }
    
    if (gv != nullptr) {
        // 注意：gv本身也是一个指向显存的指针，需要释放
        cudaFree(gv);
        gv = nullptr;
    }
    
    _size = 0;
}

// template<typename T>
// __host__ vector<T>::~vector(){
//     free();
// }


// template<typename T>
// __device__ vector<T>::vector(size_t n, size_t gridSize, size_t blockSize) : _size(n)
// {
//     _data = _size == 0 ? nullptr : (T*)_allocManager.allocate(_size * sizeof(T));

//     T* instance = libstl::create<T>(T());
//     p_uninitialized_fill_n(_data, _size, *instance, gridSize, blockSize);
// }


// template<typename T>
// __device__ vector<T>::vector(size_t n, const T& val) : _size(n)
// {
//     _data = _size == 0 ? nullptr : (T*)_allocManager.allocate(_size * sizeof(T));
//     uninitialized_fill_n(_data, _size, val);
// }


// template<typename T>
// __device__ vector<T>::vector(size_t n, const T& val, size_t gridSize, size_t blockSize) : _size(n)
// {
//     _data = _size == 0 ? nullptr : (T*)_allocManager.allocate(_size * sizeof(T));
//     p_uninitialized_fill_n(_data, _size, val, gridSize, blockSize);
// }


// template<typename T>
// __device__ vector<T>::vector(const self_type& x) : _size(x._size)
// {
//     _data = _size == 0 ? nullptr : (T*)_allocManager.allocate(_size * sizeof(T));
//     uninitialized_copy_n(x.begin(), _size, _data);
// }

// template<typename T>
// __device__ vector<T>::vector(const self_type& x, size_t gridSize, size_t blockSize) : _size(x._size)
// {
//     _data = _size == 0 ? nullptr : (T*)_allocManager.allocate(_size * sizeof(T));
//     p_uninitialized_copy_n(x.begin(), _size, _data, gridSize, blockSize);
// }

// template<typename T>
// __device__ vector<T>::vector(self_type&& x) : _size(x._size), _data(x._data)
// {
//     x._size = 0;
//     x._data = nullptr;
// }

// template<typename T>
// __device__ vector<T>::vector(const_iterator first, const_iterator last) : _size(last - first)
// {
//     iterator nfirst = (iterator)first;
//     iterator nlast = (iterator)last;

//     _data = _size == 0 ? nullptr : (T*)_allocManager.allocate(_size * sizeof(T));
//     uninitialized_copy(nfirst, nlast, _data);
// }

// template<typename T>
// __device__ vector<T>::vector(const_iterator first, const_iterator last, size_t gridSize, size_t blockSize) : _size(last - first)
// {
//     iterator nfirst = (iterator)first;
//     iterator nlast = (iterator)last;

//     _data = _size == 0 ? nullptr : (T*)_allocManager.allocate(_size * sizeof(T));
//     p_uninitialized_copy(nfirst, nlast, _data, gridSize, blockSize);
// }
    
// template<typename T>
// __host__ vector<T>::~vector()
// {
//     // 1. 先释放数据数组
//     if (_data != nullptr) {
//         cudaFree(_data);
//         _data = nullptr;
//     }
    
//     // 2. 再释放存储vector结构体的内存
//     if (gv != nullptr) {
//         cudaFree(gv);
//         gv = nullptr;
//     }
    
//     // 3. 重置大小
//     _size = 0;
// }

// template<typename T>
// __device__ vector<T>& vector<T>::operator= (const self_type& x)
// {
//     if (this == &x)
//         return *this;

//     if (_size != x._size)
//     {
//         _size = x._size;
//         _data = _size == 0 ? nullptr : (T*)_allocManager.allocate(_size * sizeof(T));
//     }

//     uninitialized_copy_n(x.begin(), _size, _data);

//     return *this;
// }

// template<typename T>
// __device__ vector<T>& vector<T>::operator=(self_type&& x)
// {
//     if (this == &x)
//         return *this;

//     _size = x._size;
//     _data = x._data;

//     x._size = 0;
//     x._data = nullptr;

//     return *this;
// }


template<typename T>
__device__ T& vector<T>::operator[] (size_t n)
{
    return _data[n];
}

template<typename T>
__device__ const T& vector<T>::operator[] (size_t n) const
{
    return _data[n];
}




// template<typename T>
// __device__ T& vector<T>::front()
// {
//     return _data[0];
// }

// template<typename T>
// __device__ const T& vector<T>::front() const
// {
//     return _data[0];
// }

// template<typename T>
// __device__ T& vector<T>::back()
// {
//     return _data[_size - 1];
// }

// template<typename T>
// __device__ const T& vector<T>::back() const
// {
//     return _data[_size - 1];
// }

// template<typename T>
// __device__ vector<T>::iterator vector<T>::begin()
// {
//     return _data;
// }

// template<typename T>
// __device__ vector<T>::const_iterator vector<T>::begin() const
// {
//     return _data;
// }

// template<typename T>
// __device__ vector<T>::const_iterator vector<T>::cbegin() const
// {
//     return _data;
// }

// template<typename T>
// __device__ vector<T>::iterator vector<T>::end()
// {
//     return _data + _size;
// }

// template<typename T>
// __device__ vector<T>::const_iterator vector<T>::end() const
// {
//     return _data + _size;
// }

// template<typename T>
// __device__ vector<T>::const_iterator vector<T>::cend() const
// {
//     return _data + _size;
// }


// template<typename T>
// __device__ void vector<T>::resize(size_t n)
// {
//     if (n == _size)
//         return;

//     T* temp = n == 0 ? nullptr : (T*)_allocManager.allocate(n * sizeof(T));

//     if (n > _size)
//     {
//         uninitialized_move_n(_data, _size, temp);
//         uninitialized_fill_n(temp + _size, n - _size, T());
//     }
//     else
//         uninitialized_move_n(_data, n, temp);

//     _size = n;
//     _data = temp;
// }



// template<typename T>
// __device__ void vector<T>::resize(size_t n, const T& val)
// {
//     if (n == _size)
//         return;

//     T* temp = n == 0 ? nullptr : (T*)_allocManager.allocate(n * sizeof(T));

//     if (n > _size)
//     {
//         uninitialized_move_n(_data, _size, temp);
//         uninitialized_fill_n(temp + _size, n - _size, val);
//     }
//     else
//         uninitialized_move_n(_data, n, temp);

//     _size = n;
//     _data = temp;
// }





}

#endif