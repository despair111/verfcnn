#ifndef __LOGUP_VERIFIER_CUH__
#define __LOGUP_VERIFIER_CUH__

#include <stdio.h>
#include <cmath>

using namespace libff;


template<typename FieldT>
class logup_verifier{
public:
    /*----------------- function -----------------*/
    logup_verifier() = default;
    logup_verifier(size_t logn);

    void read_send_p_q(FieldT *send_p, FieldT *send_q);

    FieldT *gen_random_r();

    FieldT *gen_random_lambda();

    FieldT *gen_random_rho();

    void check(FieldT *poly_res, size_t level, size_t inner);

    void final_check_p(libstl::vector<FieldT> open_res);

    void final_check_q(libstl::vector<FieldT> open_res);

    void free();

    /*----------------- data -----------------*/
    size_t logn;
    size_t n;

    FieldT *receive_p;  // +1 -1顺序
    FieldT *receive_q;

    FieldT *r_n;
    FieldT *one_r;
    FieldT *one_lambda;
    FieldT *one_rho;

    FieldT *inv_two;
    FieldT *inv_six;

    FieldT *res_p;
    FieldT *res_q;
    FieldT *res;

    FieldT *res_abcd;  // 三次多项式的系数
};

#include "logup_verifier.cu"

#endif 


