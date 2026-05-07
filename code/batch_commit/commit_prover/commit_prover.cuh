#ifndef __COMMIT_PROVER_CUH__
#define __COMMIT_PROVER_CUH__

#include <stdio.h>
#include <cmath>

using namespace libff;


template<typename FieldT>
class commit_prover{
public:
    /*----------------- function -----------------*/
    commit_prover() = default;
    commit_prover(size_t logn);

    void read_data(libstl::vector<FieldT> src, FieldT *r, size_t type);

    void read_data_logup(libstl::vector<FieldT> src, FieldT *r, size_t type);

    void commit(linear_encode<FieldT> linear_encode, merkle_tree<FieldT> mt);

    void commit(pipeline_linear_encode<FieldT> linear_encode, pipeline_merkle_tree<FieldT> mt);

    void read_gamma0_and_cal(libstl::vector<FieldT> src);

    void cal_segment_reduce(libstl::vector<FieldT> C, libstl::vector<FieldT> A, libstl::vector<FieldT> B, size_t num, size_t segment);

    void free();

    /*----------------- data -----------------*/
    size_t logn;
    size_t n;
    size_t logk;
    size_t k;

    libstl::vector<FieldT> data;

    libstl::vector<FieldT> r0;
    libstl::vector<FieldT> r1;

    libstl::vector<FieldT> C1;
    libstl::vector<FieldT> C1_trans;
    libstl::vector<FieldT> C2_trans;

    libstl::vector<FieldT> Root_idx;
    libstl::vector<FieldT> R;

    libstl::vector<FieldT> gamma0;

    libstl::vector<FieldT> c_gamma0;
    libstl::vector<FieldT> c_1;
    libstl::vector<FieldT> y_gamma0;
    libstl::vector<FieldT> y_1;

    libstl::vector<FieldT> inv_two_logn;


};

#include "commit_prover.cu"

#endif 


