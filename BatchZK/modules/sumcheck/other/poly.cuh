#ifndef __POLY_CUH__
#define __POLY_CUH__

#include "../../../fields/bigint.cuh"
#include "../../../fields/fp_e.cuh"
#include "../../../depends/libstl-cuda/vector.cuh"
#include <stdio.h>
#include <cmath>

using namespace libff;


template<typename FieldT>
class poly{
public:
    /* function */
    poly(size_t num);
    poly(size_t num, FieldT **value, size_t i, FieldT *gpu_1_2_value);
    
    FieldT *cal(FieldT *value);

    /* data */
    size_t num;   // 有几个系数（值）

    FieldT *poly_coe;   // 系数

    FieldT *poly_value;  // 值

    FieldT *gpu_1_2;

};

#include "poly.cu"

#endif 
