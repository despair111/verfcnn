#ifndef __ALT_BN128_PP_CUH__
#define __ALT_BN128_PP_CUH__

#include "alt_bn128_init.cuh"
#include "../public_params.cuh"

namespace libff {

class alt_bn128_pp {
public:
    typedef alt_bn128_Fr Fp_type;

    __device__ static void init_public_params();
};

}

#include "alt_bn128_pp.cu"

#endif
