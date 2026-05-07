
#ifndef __PIPELINE_SUMCHECK_VERIFIER_CUH__
#define __PIPELINE_SUMCHECK_VERIFIER_CUH__

#include <stdio.h>
#include <cmath>

using namespace libff;


template<typename FieldT>
class pipeline_sumcheck_verifier{
public:
    /*----------------- function -----------------*/
    pipeline_sumcheck_verifier() = default;
    pipeline_sumcheck_verifier(size_t logn);

    void read_H(FieldT *H);
    void read_H(libstl::vector<FieldT> H);

    FieldT *gen_pipeline_rv();

    /*----------------- data -----------------*/
    size_t logn;
    size_t n;

    FieldT *H;

    FieldT *one_rv;

};




#include "pipeline_sumcheck_verifier.cu"

#endif 


