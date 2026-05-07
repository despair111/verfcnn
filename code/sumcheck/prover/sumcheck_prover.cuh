#ifndef __SUMCHECK_PROVER_CUH__
#define __SUMCHECK_PROVER_CUH__

#include <stdio.h>
#include <cmath>

using namespace libff;


template<typename FieldT>
class sumcheck_prover{
public:
    /*----------------- function -----------------*/
    sumcheck_prover() = default;
    sumcheck_prover(size_t logn, size_t u);

    void read_VB(libstl::vector<FieldT> V, libstl::vector<FieldT> B, size_t num);

    FieldT* cal_poly(FieldT *rv, size_t num_n);

    void free();


    /*----------------- data -----------------*/
    size_t logn;
    size_t n;
    size_t u;

    size_t idx; // sumcheck的第几阶段

    libstl::vector<FieldT> V;
    libstl::vector<FieldT> B;

    libstl::vector<FieldT> data0;  
    libstl::vector<FieldT> data1;
    libstl::vector<FieldT> data2; // 用于记录中间结果，分别对应x0 x1 x2

    FieldT *res;

};



template<typename FieldT>
class sumcheck_prover_one{
public:
    /*----------------- function -----------------*/
    sumcheck_prover_one() = default;
    sumcheck_prover_one(size_t logn);

    void read_V(libstl::vector<FieldT> V, size_t num);

    FieldT* cal_poly(FieldT *rv, size_t num_n);

    void free();


    /*----------------- data -----------------*/
    size_t logn;
    size_t n;

    size_t idx;

    libstl::vector<FieldT> data; 

    libstl::vector<FieldT> data0;  
    libstl::vector<FieldT> data1;

    FieldT *res;
};


#include "sumcheck_prover.cu"

#endif 


