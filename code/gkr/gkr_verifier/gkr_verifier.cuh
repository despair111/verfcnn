#ifndef __GKR_VERIFIER_CUH__
#define __GKR_VERIFIER_CUH__

#include <stdio.h>
#include <cmath>

using namespace libff;


template<typename FieldT>
class gkr_verifier{
public:
    /*----------------- function -----------------*/
    gkr_verifier() = default;
    gkr_verifier(size_t bsz, size_t logn);

    FieldT *gen_random_u();
    FieldT *gen_random_v();
    FieldT *gen_alpha_beta();

    void set_uv_idx();

    void check_u(FieldT *res, size_t i, size_t k);

    void check_v(FieldT *res, size_t i, size_t k);

    void set_next_H(libstl::vector<FieldT> V_u, libstl::vector<FieldT> V_v);

    void free();

    void final_check(libstl::vector<FieldT> data);

    /*----------------- data -----------------*/
    size_t logn;
    size_t n;

    size_t bsz;

    FieldT *one_u;
    FieldT *one_v;
    FieldT *alpha_beta;

    FieldT *u;
    FieldT *v;

    size_t u_idx;
    size_t v_idx;

    FieldT *inv_two;

    FieldT *abc;

    FieldT *H;
};

#include "gkr_verifier.cu"

#endif 


