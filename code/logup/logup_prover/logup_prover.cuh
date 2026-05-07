#ifndef __LOGUP_PROVER_CUH__
#define __LOGUP_PROVER_CUH__

#include <stdio.h>
#include <cmath>

using namespace libff;


template<typename FieldT>
class logup_prover{
public:
    /*----------------- function -----------------*/
    logup_prover() = default;
    logup_prover(size_t logn);

    void read_p_q_data(libstl::vector<FieldT> p_src, libstl::vector<FieldT> q_src);

    void set_send_p_q(libstl::vector<FieldT> p_src, libstl::vector<FieldT> q_src, size_t offset_p, size_t offset_q);

    void read_r_lambda(FieldT *one_r, FieldT *one_lambda, size_t level);

    FieldT *cal_poly(FieldT *one_rho, size_t level, size_t inner);

    void free();


    /*----------------- data -----------------*/
    size_t logn;
    size_t n;

    libstl::vector<FieldT> p_data;
    libstl::vector<FieldT> q_data;

    libstl::vector<FieldT> inv_two_logn;

    FieldT *send_p;  // +1 -1顺序
    FieldT *send_q;

    // libstl::vector<FieldT> *Lk;
    libstl::vector<FieldT> Lk;
    libstl::vector<FieldT> Lk_tmp;

    FieldT *r;
    FieldT *lambda;

    libstl::vector<FieldT> p_data_sum;
    libstl::vector<FieldT> q_data_sum;
    FieldT *poly_res;

};

#include "logup_prover.cu"

#endif 


