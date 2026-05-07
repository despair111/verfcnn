#ifndef __MATMUL_VERIFIER_CUH__
#define __MATMUL_VERIFIER_CUH__

#include <stdio.h>
#include <cmath>

using namespace libff;


template<typename FieldT>
class matmul_verifier{
public:
    /*----------------- function -----------------*/
    matmul_verifier() = default;
    matmul_verifier(size_t logm, size_t logk, size_t logn);

    void gen_random_rmrn();

    void free();

    /*----------------- data -----------------*/
    size_t logn;
    size_t n;
    size_t logm;
    size_t m;
    size_t logk;
    size_t k;

    FieldT *rn;
    FieldT *rm;
    FieldT *rk;



};

#include "matmul_verifier.cu"

#endif 
