#ifndef __COMMIT_VERIFIER_CUH__
#define __COMMIT_VERIFIER_CUH__

#include <stdio.h>
#include <cmath>

using namespace libff;


template<typename FieldT>
class commit_verifier{
public:
    /*----------------- function -----------------*/
    commit_verifier() = default;
    commit_verifier(size_t logn);

    libstl::vector<FieldT> gen_gamma0();

    void eval(linear_encode<FieldT> linear_encode, merkle_tree<FieldT> mt, libstl::vector<FieldT> C1, libstl::vector<FieldT> C1_trans, libstl::vector<FieldT> C2_trans, libstl::vector<FieldT> c_gamma0, libstl::vector<FieldT> c_1, libstl::vector<FieldT> y_gamma0, libstl::vector<FieldT> y_1, libstl::vector<FieldT> r0, libstl::vector<FieldT> r1, libstl::vector<FieldT> Root_idx);

    void eval(pipeline_linear_encode<FieldT> linear_encode, pipeline_merkle_tree<FieldT> mt, libstl::vector<FieldT> C1, libstl::vector<FieldT> C1_trans, libstl::vector<FieldT> C2_trans, libstl::vector<FieldT> c_gamma0, libstl::vector<FieldT> c_1, libstl::vector<FieldT> y_gamma0, libstl::vector<FieldT> y_1, libstl::vector<FieldT> r0, libstl::vector<FieldT> r1, libstl::vector<FieldT> Root_idx);

    void free();

    /*----------------- data -----------------*/
    size_t logn;
    size_t n;
    size_t logk;
    size_t k;

    libstl::vector<FieldT> gamma0;

    libstl::vector<FieldT> y;


};

#include "commit_verifier.cu"

#endif 


