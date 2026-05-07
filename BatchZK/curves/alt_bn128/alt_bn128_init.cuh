#ifndef __ALT_BN128_INIT_CUH__
#define __ALT_BN128_INIT_CUH__

#include "../../fields/fp.cuh"


namespace libff {

__device__ static const mp_size_t_ alt_bn128_r_bitcount = 254;
__device__ static const mp_size_t_ GMP_NUMB_BITS_ = sizeof(mp_limb_t_) * 8;

__device__ static const mp_size_t_ alt_bn128_r_limbs = (alt_bn128_r_bitcount+GMP_NUMB_BITS_-1)/GMP_NUMB_BITS_;

extern __device__ Fp_params<alt_bn128_r_limbs> alt_bn128_fp_params_r;

typedef Fp_model<alt_bn128_r_limbs> alt_bn128_Fr;

__device__ void init_alt_bn128_params();

}

#include "alt_bn128_init.cu"

#endif