#ifndef __SUMCHECK_VERIFIER_CUH__
#define __SUMCHECK_VERIFIER_CUH__

#include "../../../fields/bigint.cuh"
#include "../../../fields/fp_e.cuh"
#include <stdio.h>
#include <cmath>

using namespace libff;


template<typename FieldT>
class sumcheck_verifier{
public:
    /*----------------- function -----------------*/
    sumcheck_verifier() = default;
    sumcheck_verifier(size_t n, size_t max_exp);

    void read_data(FieldT *H);

    void get_poly(FieldT **res);

    void check();

    FieldT *generate_random_value();

    /*----------------- data -----------------*/
    size_t n;
    size_t max_exp;

    FieldT **H;

    poly<FieldT> *sumcheck_poly;

    FieldT *gpu_0;
    FieldT *gpu_1;
    FieldT *gpu_1_2;  

    FieldT *random_value_temp; 

    FieldT **random_value;
    FieldT **gpu_random_value;

    FieldT *one_rand;

};

#include "sumcheck_verifier.cu"

#endif 
