#ifndef __MATMUL_PROVER_CUH__
#define __MATMUL_PROVER_CUH__

#include <stdio.h>
#include <cmath>

using namespace libff;


template<typename FieldT>
class matmul_prover{
public:
    /*----------------- function -----------------*/
    matmul_prover() = default;
    matmul_prover(size_t logm, size_t logk, size_t logn);

    void read_data(libstl::vector<FieldT> A_src, libstl::vector<FieldT> B_src, libstl::vector<FieldT> C_src);

    void get_rmrn(FieldT *rm, FieldT*rn);

    void free();

    /*----------------- data -----------------*/
    size_t logn;
    size_t n;
    size_t logm;
    size_t m;
    size_t logk;
    size_t k;

    libstl::vector<FieldT> A;
    libstl::vector<FieldT> *B;
    libstl::vector<FieldT> C;

    size_t B_flag;


};

#include "matmul_prover.cu"

#endif 
