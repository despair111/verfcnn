#ifndef __FP_E_CU__
#define __FP_E_CU__

#include "fp_e.cuh"
#include <assert.h>
#include <stdio.h>

namespace libff {

__device__ inline ulong mac_with_carry(ulong a, ulong b, ulong c, ulong *d) 
{
    ulong lo, hi;
    asm
    (
        "mad.lo.cc.u64 %0, %2, %3, %4;\r\n"
        "madc.hi.u64   %1, %2, %3,  0;\r\n"
        "add.cc.u64    %0, %0, %5;    \r\n"
        "addc.u64      %1, %1,  0;    \r\n"
        : "=l"(lo), "=l"(hi) : "l"(a), "l"(b), "l"(c), "l"(*d)
    );

    *d = hi;
    return lo;
}

// Returns a + b, puts the carry in d
__device__ inline ulong add_with_carry(ulong a, ulong *b) 
{
    ulong lo, hi;
    asm
    ( 
        "add.cc.u64 %0, %2, %3;\r\n"
        "addc.u64   %1,  0,  0;\r\n"
        : "=l"(lo), "=l"(hi) : "l"(a), "l"(*b)
    );

    *b = hi;
    return lo;
}

__device__ Fp_e_model::Fp_e_model(const bigint<4>& b) : mont_repr(*fp_e_Rsquared)
{
    *this *= b;
}

__device__ Fp_e_model::Fp_e_model(const long x, const bool is_unsigned)
{
    mont_repr.clear();
    size_t n = 4;
    if (is_unsigned || x >= 0)
        mont_repr.data[0] = (mp_limb_t_)x;
    else
        mpn_sub__1_(this->mont_repr.data, fp_e_modulus->data, n, (mp_limb_t_)-x);

    *this *= *fp_e_Rsquared;
}


__device__ bool Fp_e_model::operator==(const Fp_e_model& other) const
{
    return (this->mont_repr == other.mont_repr);
}

__device__ bool Fp_e_model::operator!=(const Fp_e_model& other) const
{
    return (this->mont_repr != other.mont_repr);
}


__device__ Fp_e_model& Fp_e_model::operator+=(const Fp_e_model& other)
{
    mont_repr += other.mont_repr;
    if (mont_repr >= *fp_e_modulus)
        mont_repr -= *fp_e_modulus;
    return *this;
}

__device__ Fp_e_model& Fp_e_model::operator+=(const volatile Fp_e_model& other) volatile
{
    Fp_e_model& self = *const_cast<Fp_e_model*>(this);
    self.mont_repr += other.mont_repr;
    if (self.mont_repr >= *fp_e_modulus)
        self.mont_repr -= *fp_e_modulus;

    return self;
}

__device__ Fp_e_model& Fp_e_model::operator-=(const Fp_e_model& other)
{
    if (mont_repr >= other.mont_repr)
        mont_repr -= other.mont_repr;
    else
        mont_repr -= other.mont_repr, mont_repr += *fp_e_modulus;
    return *this;
}

__device__ Fp_e_model& Fp_e_model::operator*=(const bigint<4>& other)
{
    size_t n = 4;
    mp_limb_t_ t[6] = { 0 };

    for (size_t i = 0; i < n; i++) 
    {
        mp_limb_t_ carry = 0;
        for (size_t j = 0; j < n; j++)
            t[j] = mac_with_carry(mont_repr.data[j], other.data[i], t[j], &carry);

        t[n] = add_with_carry(t[n], &carry);
        t[n + 1] = carry;

        carry = 0;
        mp_limb_t_ m = fp_e_inv * t[0];
        mac_with_carry(m, fp_e_modulus->data[0], t[0], &carry);

        for (size_t j = 1; j < n; j++)
            t[j - 1] = mac_with_carry(m, fp_e_modulus->data[j], t[j], &carry);

        t[n - 1] = add_with_carry(t[n], &carry);
        t[n] = t[n + 1] + carry;
    }

    for (size_t i = 0; i < n; i++) 
        mont_repr.data[i] = t[i];

    if (mont_repr >= *fp_e_modulus) 
        mont_repr -= *fp_e_modulus;

    return *this;
}

__device__ Fp_e_model& Fp_e_model::operator*=(const Fp_e_model& other)
{
    return *this *= other.mont_repr;
}

__device__ Fp_e_model& Fp_e_model::invert()
{
    size_t n = 4;
    mpz_t_ zg;
    mpz_init_2_(zg, (n + 1) * 8 * sizeof(mp_limb_t_));

    mpz_t_ zs;
    mpz_init_2_(zs, (n + 1) * 8 * sizeof(mp_limb_t_));

    mpz_t_ zv;
    mpz_init_2_(zv, (n + 1) * 8 * sizeof(mp_limb_t_));
    fp_e_modulus->to_mpz(zv);

    mpz_t_ zu;
    mpz_init_2_(zu, (n + 1) * 8 * sizeof(mp_limb_t_));
    mont_repr.to_mpz(zu);

    mpz_gcd_ext(zg, zs, NULL, zu, zv);

    mpz_t_ zr;
    mpz_init_2_(zr, ( n+ 1) * 8 * sizeof(mp_limb_t_));

    mpz_t_div_q_r_(NULL, zr, zs, zv);
    mont_repr.clear();
    mpn_copyi_(mont_repr.data, zr->_mp_d, abs(zr->_mp_size));

    if (zr->_mp_size < 0)
        mpn_sub__n_(this->mont_repr.data, fp_e_modulus->data, this->mont_repr.data, n);

    mpz_clear_(zg);
    mpz_clear_(zs);
    mpz_clear_(zv);
    mpz_clear_(zu);
    mpz_clear_(zr);

    *this *= *fp_e_Rcubed;
    return *this;
}

__device__ Fp_e_model Fp_e_model::inverse() const
{
    Fp_e_model r(*this);
    return (r.invert());
}


// template<mp_size_t_ n>
// __device__ Fp_model<n> Fp_model<n>::random_element() const
// {
//     /* note that as Montgomery representation is a bijection then
//        selecting a random element of {xR} is the same as selecting a
//        random element of {x} */

// //     Fp_model<n> r(params);
// //     static const mp_size_t_ GMP_NUMB_BITS_ = sizeof(mp_limb_t_) * 8;

// //     do
// //     {
// //         r.mont_repr.randomize();

// //         /* clear all bits higher than MSB of modulus */
// //         size_t bitno = GMP_NUMB_BITS_ * n - 1;
// //         while (params->modulus->test_bit(bitno) == false)
// //         {
// //             const size_t part = bitno/GMP_NUMB_BITS_;
// //             const size_t bit = bitno - (GMP_NUMB_BITS_*part);

// //             r.mont_repr.data[part] &= ~(1ul<<bit);

// //             bitno--;
// //         }
// //     }
// //    /* if r.data is still >= modulus -- repeat (rejection sampling) */
// //     while (mpn_cmp_(r.mont_repr.data, params->modulus->data, n) >= 0);

// //     return r;

//     Fp_model<n> r(params);
//     r.mont_repr.randomize();
//     r *= *params->Rsquared;
//     return r;
// }


__device__ void Fp_e_model::set_ulong(const unsigned long x)
{
    this->mont_repr.clear();
    this->mont_repr.data[0] = x;
    *this *= *fp_e_Rsquared;
}

__device__ bigint<4> Fp_e_model::as_bigint() const
{
    bigint<4> one;
    one.clear();
    one.data[0] = 1;
    
    Fp_e_model res(*this);
    res *= one;
    return res.mont_repr;
}

__device__ unsigned long Fp_e_model::as_ulong() const
{
    return as_bigint().as_ulong();
}



}

#endif