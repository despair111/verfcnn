#ifndef __ITEM_CUH__
#define __ITEM_CUH__

#include "../../../fields/bigint.cuh"
#include "../../../fields/fp_e.cuh"
#include "../../../depends/libstl-cuda/vector.cuh"
#include <stdio.h>
#include <cmath>

using namespace libff;


template<typename FieldT>
class Item{
public:
    /* function */
    Item() = default;
    Item(size_t exp, size_t n);

    void read_data(size_t exp, size_t n, cpu_mem **new_data);

    void read_data(size_t exp, size_t n, cpu_mem **new_data, cudaStream_t stream);

    void read_data(libstl::vector<FieldT> *new_data);

    void read_data(libstl::vector<FieldT> *new_data, cudaStream_t stream);

    /* data */
    size_t exp;
    size_t num;
    libstl::vector<FieldT> *data; 
};

#include "item.cu"

#endif 
