#ifndef __GKR_PROVER_CUH__
#define __GKR_PROVER_CUH__

#include <stdio.h>
#include <cmath>

using namespace libff;


template<typename FieldT>
class gkr_prover{
public:
    /*----------------- function -----------------*/
    gkr_prover() = default;
    gkr_prover(size_t bsz, size_t logn);

    void read_data(libstl::vector<FieldT> src);

    void init_phase_one(size_t i);

    void init_phase_two(size_t i);

    FieldT *cal_poly_phase_one(FieldT *r, size_t i, size_t k);

    FieldT *cal_poly_phase_two(FieldT *r, size_t i, size_t k);

    void cal_alpha_beta(FieldT *alpha_beta, size_t i);

    void free();

    /*----------------- data -----------------*/
    size_t logn;
    size_t n;
    size_t bsz;

    libstl::vector<FieldT> data;

    libstl::vector<FieldT> H;

    libstl::vector<FieldT> G;

    libstl::vector<FieldT> Ahg;
    libstl::vector<FieldT> Af1;

    // libstl::vector<FieldT> *U;
    // libstl::vector<FieldT> *V;
    libstl::vector<FieldT> U;
    libstl::vector<FieldT> V;

    size_t U_flag;
    size_t V_flag;

    libstl::vector<FieldT> tmp_data;
    libstl::vector<FieldT> data0;
    libstl::vector<FieldT> data1;
    libstl::vector<FieldT> data2;

    FieldT *res;

    libstl::vector<FieldT> V_u;
    libstl::vector<FieldT> V_v;

};

#include "gkr_prover.cu"

#endif 


