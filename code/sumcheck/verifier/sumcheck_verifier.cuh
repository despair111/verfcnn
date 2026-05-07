#ifndef __SUMCHECK_VERIFIER_CUH__
#define __SUMCHECK_VERIFIER_CUH__

#include <stdio.h>
#include <cmath>

using namespace libff;


template<typename FieldT>
class sumcheck_verifier{
public:
    /*----------------- function -----------------*/
    sumcheck_verifier() = default;
    sumcheck_verifier(size_t logn, size_t u);

    void set_idx();

    void read_H(FieldT *H);

    void read_H(libstl::vector<FieldT> H);

    void read_VB(libstl::vector<FieldT> V, libstl::vector<FieldT> B, size_t num);

    FieldT *gen_random_value();

    void check(FieldT *res);

    void final_check(libstl::vector<FieldT> y);

    void final_check_1(libstl::vector<FieldT> x, libstl::vector<FieldT> y);

    void free();

    /*----------------- data -----------------*/
    size_t logn;
    size_t n;
    size_t u;
    size_t idx; // sumcheck的第几阶段

    FieldT *H;

    FieldT **random_value;
    FieldT *gpu_random_value;

    libstl::vector<FieldT> V;
    libstl::vector<FieldT> B;

    libstl::vector<FieldT> data;
    FieldT *Br;

    FieldT *inv_two;

    FieldT *abc;

    FieldT *res;

};



template<typename FieldT>
class sumcheck_verifier_one{
public:
    /*----------------- function -----------------*/
    sumcheck_verifier_one() = default;
    sumcheck_verifier_one(size_t logn);

    void set_idx();

    void read_H(FieldT *H);

    void read_H(libstl::vector<FieldT> H);

    void read_V(libstl::vector<FieldT> V, size_t num);

    FieldT *gen_random_value();

    void check(FieldT *res);

    void final_check(libstl::vector<FieldT> y);

    void free();


    /*----------------- data -----------------*/
    size_t logn;
    size_t n;

    size_t idx;

    FieldT *H;

    libstl::vector<FieldT> data;

    FieldT **random_value;
    FieldT *gpu_random_value;

    FieldT *abc;



};

#include "sumcheck_verifier.cu"

#endif 
