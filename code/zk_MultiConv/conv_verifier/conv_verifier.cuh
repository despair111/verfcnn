#ifndef __CONV_VERIFIER_CUH__
#define __CONV_VERIFIER_CUH__

#include <stdio.h>
#include <cmath>

using namespace libff;


template<typename FieldT>
class conv_verifier{
public:
    /*----------------- function -----------------*/
    conv_verifier() = default;
    conv_verifier(size_t c, size_t d, size_t N, size_t K, size_t u);

    FieldT *gen_rd();

    void get_S_XW(FieldT *S_XW);

    void free();

    /*----------------- data -----------------*/
    size_t c;
    size_t d; 
    size_t N; 
    size_t K; 
    size_t u;

    size_t logc;
    size_t logd;
    size_t logN;
    size_t logK;

    FieldT* rd;

    FieldT* S_XW;

};

#include "conv_verifier.cu"

#endif 
