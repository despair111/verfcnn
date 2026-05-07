#ifndef __FP_E_CUH__
#define __FP_E_CUH__

#include "bigint.cuh"
#include "../mini-mp-cuda/mini-mp-cuda.cuh"

namespace libff {

__device__ bigint<4>* fp_e_modulus; 
__device__ bigint<4>* fp_e_Rsquared;
__device__ bigint<4>* fp_e_Rcubed;
__device__ mp_limb_t_ fp_e_inv;

__device__ void fp_e_init(){
    fp_e_modulus = new bigint<4>("21888242871839275222246405745257275088548364400416034343698204186575808495617");
    fp_e_Rsquared = new bigint<4>("944936681149208446651664254269745548490766851729442924617792859073125903783");
    fp_e_Rcubed = new bigint<4>("5866548545943845227489894872040244720403868105578784105281690076696998248512");
    fp_e_inv = 0xc2e1f593efffffff;
}

class Fp_e_model {
public:
    bigint<4> mont_repr;

    __device__ Fp_e_model() = default;
    __device__ Fp_e_model(const long x, const bool is_unsigned = false);
    __device__ Fp_e_model(const bigint<4>& b);
    __device__ Fp_e_model(const Fp_e_model& other) = default;
    
    __device__ Fp_e_model& operator=(const Fp_e_model& other) = default;

    __device__ bool operator==(const Fp_e_model& other) const;
    __device__ bool operator!=(const Fp_e_model& other) const;

    __device__ Fp_e_model& operator+=(const Fp_e_model& other);
    __device__ Fp_e_model& operator+=(const volatile Fp_e_model& other) volatile;
    // __device__ Fp_e_model& operator+=(const Fp_e_model& other);
    __device__ Fp_e_model& operator-=(const Fp_e_model& other); 

    __device__ Fp_e_model& operator*=(const bigint<4>& other);
    __device__ Fp_e_model& operator*=(const Fp_e_model& other); 

    // __device__ Fp_e_model operator+(Fp_e_model other) const; 
    // __device__ Fp_e_model operator-(Fp_e_model other) const;
    // __device__ Fp_e_model operator*(const Fp_e_model& other) const;
    // __device__ Fp_e_model operator-() const;

    // __device__ Fp_e_model random_element() const;
    __device__ Fp_e_model& invert();                      
    __device__ Fp_e_model inverse() const;

    __device__ void set_ulong(const unsigned long x);
    __device__ bigint<4> as_bigint() const; 
    __device__ unsigned long as_ulong() const;
};

__device__ Fp_e_model operator+(const Fp_e_model& a, const Fp_e_model& b)
{
    Fp_e_model res(a);
    res += b;
    return res;
}

// __device__ volatile Fp_e_model operator+(const volatile Fp_e_model& a, const volatile Fp_e_model& b)
// {
//     volatile Fp_e_model res(a);
//     res += b;
//     return res;
// }

__device__ Fp_e_model operator-(const Fp_e_model& a, const Fp_e_model& b)
{
    Fp_e_model res(a);
    res -= b;
    return res;
}

__device__ Fp_e_model operator*(const Fp_e_model& a, const Fp_e_model& b)
{
    Fp_e_model res(a);
    res *= b;
    return res;
}

}

#include "fp_e.cu"

#endif