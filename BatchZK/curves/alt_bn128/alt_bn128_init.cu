#ifndef __ALT_BN128_INIT_CU__
#define __ALT_BN128_INIT_CU__

namespace libff {
 
__device__ Fp_params<alt_bn128_r_limbs> alt_bn128_fp_params_r;


__device__ void init_alt_bn128_params()
{
    typedef bigint<alt_bn128_r_limbs> bigint_r;
    // typedef bigint<alt_bn128_q_limbs> bigint_q;

    assert(sizeof(mp_limb_t_) == 8 || sizeof(mp_limb_t_) == 4);

    // fr
    alt_bn128_fp_params_r.modulus = new bigint_r("21888242871839275222246405745257275088548364400416034343698204186575808495617");
    if (sizeof(mp_limb_t_) == 8)
    {
        alt_bn128_fp_params_r.Rsquared = new bigint_r("944936681149208446651664254269745548490766851729442924617792859073125903783");
        alt_bn128_fp_params_r.Rcubed = new bigint_r("5866548545943845227489894872040244720403868105578784105281690076696998248512");
        alt_bn128_fp_params_r.inv = 0xc2e1f593efffffff;
    }
    if (sizeof(mp_limb_t_) == 4)
    {
        alt_bn128_fp_params_r.Rsquared = new bigint_r("944936681149208446651664254269745548490766851729442924617792859073125903783");
        alt_bn128_fp_params_r.Rcubed = new bigint_r("5866548545943845227489894872040244720403868105578784105281690076696998248512");
        alt_bn128_fp_params_r.inv = 0xefffffff;
    }
    alt_bn128_fp_params_r.num_limbs = alt_bn128_r_limbs;
    alt_bn128_fp_params_r.num_bits = 254;
    alt_bn128_fp_params_r.euler = new bigint_r("10944121435919637611123202872628637544274182200208017171849102093287904247808");
    alt_bn128_fp_params_r.s = 28;
    alt_bn128_fp_params_r.t = new bigint_r("81540058820840996586704275553141814055101440848469862132140264610111");
    alt_bn128_fp_params_r.t_minus_1_over_2 = new bigint_r("40770029410420498293352137776570907027550720424234931066070132305055");
    alt_bn128_fp_params_r.multiplicative_generator = new bigint_r("5");
    alt_bn128_fp_params_r.root_of_unity = new bigint_r("19103219067921713944291392827692070036145651957329286315305642004821462161904");
    alt_bn128_fp_params_r.nqr = new bigint_r("5");
    alt_bn128_fp_params_r.nqr_to_t = new bigint_r("19103219067921713944291392827692070036145651957329286315305642004821462161904");
    alt_bn128_fp_params_r.zero = new alt_bn128_Fr(&alt_bn128_fp_params_r);
    alt_bn128_fp_params_r.zero->init_zero();
    alt_bn128_fp_params_r.one = new alt_bn128_Fr(&alt_bn128_fp_params_r);
    alt_bn128_fp_params_r.one->init_one();
}

}

#endif
