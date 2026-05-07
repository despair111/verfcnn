#ifndef __SHA256_CUH__
#define __SHA256_CUH__

typedef unsigned int u32;

typedef struct sha256_ctx
{
  u32 h[8];

  u32 w0[4];
  u32 w1[4];
  u32 w2[4];
  u32 w3[4];

  int len;

} sha256_ctx_t;

typedef struct sha256_digest{
    u32 h[8];
} sha256_digest_t;

__constant__ u32 k_sha256[64] = {
	0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
	0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
	0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
	0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
	0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
	0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
	0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
	0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
};
 
/*************************** HEADER FILES ***************************/
#include <stdlib.h>
#include <memory.h>
/****************************** MACROS ******************************/
#define SHA256_BLOCK_SIZE 32            // SHA256 outputs a 32 byte digest

/****************************** MACROS ******************************/
#define SHIFT_RIGHT_32(x,n) ((x) >> (n))
#define ROTL32(a,b) (((a) << (b)) | ((a) >> (32-(b))))
#define ROTR32(a,b) (((a) >> (b)) | ((a) << (32-(b))))


#define SHA256_S0_S(x) (ROTL32 ((x), 25u) ^ ROTL32 ((x), 14u) ^ SHIFT_RIGHT_32 ((x),  3u))
#define SHA256_S1_S(x) (ROTL32 ((x), 15u) ^ ROTL32 ((x), 13u) ^ SHIFT_RIGHT_32 ((x), 10u))
#define SHA256_S2_S(x) (ROTL32 ((x), 30u) ^ ROTL32 ((x), 19u) ^ ROTL32 ((x), 10u))
#define SHA256_S3_S(x) (ROTL32 ((x), 26u) ^ ROTL32 ((x), 21u) ^ ROTL32 ((x),  7u))

#define SHA256_S0(x) (ROTL32 ((x), 25u) ^ ROTL32 ((x), 14u) ^ SHIFT_RIGHT_32 ((x),  3u))
#define SHA256_S1(x) (ROTL32 ((x), 15u) ^ ROTL32 ((x), 13u) ^ SHIFT_RIGHT_32 ((x), 10u))
#define SHA256_S2(x) (ROTL32 ((x), 30u) ^ ROTL32 ((x), 19u) ^ ROTL32 ((x), 10u))
#define SHA256_S3(x) (ROTL32 ((x), 26u) ^ ROTL32 ((x), 21u) ^ ROTL32 ((x),  7u))

#define SHA256_F0(x,y,z)  (((x) & (y)) | ((z) & ((x) ^ (y))))
#define SHA256_F1(x,y,z)  ((z) ^ ((x) & ((y) ^ (z))))
#define SHA256_F0o(x,y,z) (SHA256_F0 ((x), (y), (z)))
#define SHA256_F1o(x,y,z) (SHA256_F1 ((x), (y), (z)))

__device__ u32 hc_add3 (const u32 a, const u32 b, const u32 c)
{
  return a + b + c;
}

__device__ u32 hc_add3_S (const u32 a, const u32 b, const u32 c)
{
  return a + b + c;
}

__device__ void set_mark_1x4_S (u32 *v, const u32 offset)
{
  const u32 c = (offset & 15) / 4;
  const u32 r = 0xff << ((offset & 3) * 8);

  v[0] = (c == 0) ? r : 0;
  v[1] = (c == 1) ? r : 0;
  v[2] = (c == 2) ? r : 0;
  v[3] = (c == 3) ? r : 0;
}


__device__ void append_helper_1x4_S (u32 *r, const u32 v, const u32 *m)
{
  r[0] |= v & m[0];
  r[1] |= v & m[1];
  r[2] |= v & m[2];
  r[3] |= v & m[3];
}

__device__ void append_0x80_4x4_S (u32 *w0, u32 *w1, u32 *w2, u32 *w3, const u32 offset)
{
  u32 v[4];

  set_mark_1x4_S (v, offset);

  const u32 offset16 = offset / 16;

  append_helper_1x4_S (w0, ((offset16 == 0) ? 0x80808080 : 0), v);
  append_helper_1x4_S (w1, ((offset16 == 1) ? 0x80808080 : 0), v);
  append_helper_1x4_S (w2, ((offset16 == 2) ? 0x80808080 : 0), v);
  append_helper_1x4_S (w3, ((offset16 == 3) ? 0x80808080 : 0), v);
}



#define SHA256_STEP_S(F0,F1,a,b,c,d,e,f,g,h,x,K)  \
{                                                 \
  h = hc_add3_S (h, K, x);                        \
  h = hc_add3_S (h, SHA256_S3_S (e), F1 (e,f,g)); \
  d += h;                                         \
  h = hc_add3_S (h, SHA256_S2_S (a), F0 (a,b,c)); \
}

#define SHA256_EXPAND_S(x,y,z,w) (SHA256_S1_S (x) + y + SHA256_S0_S (z) + w)

#define SHA256_STEP(F0,F1,a,b,c,d,e,f,g,h,x,K)    \
{                                                 \
  h = hc_add3 (h, K, x);              \
  h = hc_add3 (h, SHA256_S3 (e), F1 (e,f,g));     \
  d += h;                                         \
  h = hc_add3 (h, SHA256_S2 (a), F0 (a,b,c));     \
}

#define SHA256_EXPAND(x,y,z,w) (SHA256_S1 (x) + y + SHA256_S0 (z) + w)



#define ROUND_EXPAND_S()                            \
  {                                                   \
    w0_t = SHA256_EXPAND_S (we_t, w9_t, w1_t, w0_t);  \
    w1_t = SHA256_EXPAND_S (wf_t, wa_t, w2_t, w1_t);  \
    w2_t = SHA256_EXPAND_S (w0_t, wb_t, w3_t, w2_t);  \
    w3_t = SHA256_EXPAND_S (w1_t, wc_t, w4_t, w3_t);  \
    w4_t = SHA256_EXPAND_S (w2_t, wd_t, w5_t, w4_t);  \
    w5_t = SHA256_EXPAND_S (w3_t, we_t, w6_t, w5_t);  \
    w6_t = SHA256_EXPAND_S (w4_t, wf_t, w7_t, w6_t);  \
    w7_t = SHA256_EXPAND_S (w5_t, w0_t, w8_t, w7_t);  \
    w8_t = SHA256_EXPAND_S (w6_t, w1_t, w9_t, w8_t);  \
    w9_t = SHA256_EXPAND_S (w7_t, w2_t, wa_t, w9_t);  \
    wa_t = SHA256_EXPAND_S (w8_t, w3_t, wb_t, wa_t);  \
    wb_t = SHA256_EXPAND_S (w9_t, w4_t, wc_t, wb_t);  \
    wc_t = SHA256_EXPAND_S (wa_t, w5_t, wd_t, wc_t);  \
    wd_t = SHA256_EXPAND_S (wb_t, w6_t, we_t, wd_t);  \
    we_t = SHA256_EXPAND_S (wc_t, w7_t, wf_t, we_t);  \
    wf_t = SHA256_EXPAND_S (wd_t, w8_t, w0_t, wf_t);  \
  }

#define ROUND_STEP_S(i)                                                                   \
  {                                                                                         \
    SHA256_STEP_S (SHA256_F0o, SHA256_F1o, a, b, c, d, e, f, g, h, w0_t, k_sha256[i +  0]); \
    SHA256_STEP_S (SHA256_F0o, SHA256_F1o, h, a, b, c, d, e, f, g, w1_t, k_sha256[i +  1]); \
    SHA256_STEP_S (SHA256_F0o, SHA256_F1o, g, h, a, b, c, d, e, f, w2_t, k_sha256[i +  2]); \
    SHA256_STEP_S (SHA256_F0o, SHA256_F1o, f, g, h, a, b, c, d, e, w3_t, k_sha256[i +  3]); \
    SHA256_STEP_S (SHA256_F0o, SHA256_F1o, e, f, g, h, a, b, c, d, w4_t, k_sha256[i +  4]); \
    SHA256_STEP_S (SHA256_F0o, SHA256_F1o, d, e, f, g, h, a, b, c, w5_t, k_sha256[i +  5]); \
    SHA256_STEP_S (SHA256_F0o, SHA256_F1o, c, d, e, f, g, h, a, b, w6_t, k_sha256[i +  6]); \
    SHA256_STEP_S (SHA256_F0o, SHA256_F1o, b, c, d, e, f, g, h, a, w7_t, k_sha256[i +  7]); \
    SHA256_STEP_S (SHA256_F0o, SHA256_F1o, a, b, c, d, e, f, g, h, w8_t, k_sha256[i +  8]); \
    SHA256_STEP_S (SHA256_F0o, SHA256_F1o, h, a, b, c, d, e, f, g, w9_t, k_sha256[i +  9]); \
    SHA256_STEP_S (SHA256_F0o, SHA256_F1o, g, h, a, b, c, d, e, f, wa_t, k_sha256[i + 10]); \
    SHA256_STEP_S (SHA256_F0o, SHA256_F1o, f, g, h, a, b, c, d, e, wb_t, k_sha256[i + 11]); \
    SHA256_STEP_S (SHA256_F0o, SHA256_F1o, e, f, g, h, a, b, c, d, wc_t, k_sha256[i + 12]); \
    SHA256_STEP_S (SHA256_F0o, SHA256_F1o, d, e, f, g, h, a, b, c, wd_t, k_sha256[i + 13]); \
    SHA256_STEP_S (SHA256_F0o, SHA256_F1o, c, d, e, f, g, h, a, b, we_t, k_sha256[i + 14]); \
    SHA256_STEP_S (SHA256_F0o, SHA256_F1o, b, c, d, e, f, g, h, a, wf_t, k_sha256[i + 15]); \
  }

// /*********************** FUNCTION DEFINITIONS ***********************/
__device__ void cuda_sha256_transform(const u32 *w0, const u32 *w1, const u32 *w2, const u32 *w3, u32 *digest)
{
	u32 a = digest[0];
  	u32 b = digest[1];
  	u32 c = digest[2];
  	u32 d = digest[3];
  	u32 e = digest[4];
  	u32 f = digest[5];
  	u32 g = digest[6];
  	u32 h = digest[7];

	u32 w0_t = w0[0];
 	u32 w1_t = w0[1];
  	u32 w2_t = w0[2];
  	u32 w3_t = w0[3];
  	u32 w4_t = w1[0];
  	u32 w5_t = w1[1];
  	u32 w6_t = w1[2];
  	u32 w7_t = w1[3];
  	u32 w8_t = w2[0];
  	u32 w9_t = w2[1];
  	u32 wa_t = w2[2];
  	u32 wb_t = w2[3];
  	u32 wc_t = w3[0];
  	u32 wd_t = w3[1];
  	u32 we_t = w3[2];
  	u32 wf_t = w3[3];

	ROUND_STEP_S (0);
  	for (int i = 16; i < 64; i += 16){
    	ROUND_EXPAND_S (); ROUND_STEP_S (i);
	}

	digest[0] += a;
  	digest[1] += b;
  	digest[2] += c;
  	digest[3] += d;
  	digest[4] += e;
  	digest[5] += f;
  	digest[6] += g;
  	digest[7] += h;
}

__device__ void cuda_sha256_init(sha256_ctx_t *ctx, u32* data1, u32* data2)
{
	ctx->len = 0;
	ctx->h[0] = 0x6a09e667;
	ctx->h[1] = 0xbb67ae85;
	ctx->h[2] = 0x3c6ef372;
	ctx->h[3] = 0xa54ff53a;
	ctx->h[4] = 0x510e527f;
	ctx->h[5] = 0x9b05688c;
	ctx->h[6] = 0x1f83d9ab;
	ctx->h[7] = 0x5be0cd19;

	ctx->w0[0] = ((u32*)data1)[0];
    ctx->w0[1] = ((u32*)data1)[1];
    ctx->w0[2] = ((u32*)data1)[2];
    ctx->w0[3] = ((u32*)data1)[3];

    ctx->w1[0] = ((u32*)data1)[4];
    ctx->w1[1] = ((u32*)data1)[5];
    ctx->w1[2] = ((u32*)data1)[6];
    ctx->w1[3] = ((u32*)data1)[7];

    ctx->w2[0] = ((u32*)data2)[0];
    ctx->w2[1] = ((u32*)data2)[1];
    ctx->w2[2] = ((u32*)data2)[2];
    ctx->w2[3] = ((u32*)data2)[3];

    ctx->w3[0] = ((u32*)data2)[4];
    ctx->w3[1] = ((u32*)data2)[5];
    ctx->w3[2] = ((u32*)data2)[6];
    ctx->w3[3] = ((u32*)data2)[7];
}

__device__ void cuda_sha256_update_64 (sha256_ctx_t *ctx){
	const int pos = 0;
	ctx->len += 64;
	cuda_sha256_transform (ctx->w0, ctx->w1, ctx->w2, ctx->w3, ctx->h);

    ctx->w0[0] = 0;
    ctx->w0[1] = 0;
    ctx->w0[2] = 0;
    ctx->w0[3] = 0;
    ctx->w1[0] = 0;
    ctx->w1[1] = 0;
    ctx->w1[2] = 0;
    ctx->w1[3] = 0;
    ctx->w2[0] = 0;
    ctx->w2[1] = 0;
    ctx->w2[2] = 0;
    ctx->w2[3] = 0;
    ctx->w3[0] = 0;
    ctx->w3[1] = 0;
    ctx->w3[2] = 0;
    ctx->w3[3] = 0;
}

__device__ void cuda_sha256_final(sha256_ctx_t *ctx, u32* res)
{
	const int pos = ctx->len & 63;
	append_0x80_4x4_S (ctx->w0, ctx->w1, ctx->w2, ctx->w3, pos ^ 3);
	ctx->w3[2] = 0;
  	ctx->w3[3] = ctx->len * 8;
	cuda_sha256_transform (ctx->w0, ctx->w1, ctx->w2, ctx->w3, ctx->h);

	res[0] = ctx->h[0];
	res[1] = ctx->h[1];
	res[2] = ctx->h[2];
	res[3] = ctx->h[3];

	res[4] = ctx->h[4];
	res[5] = ctx->h[5];
	res[6] = ctx->h[6];
	res[7] = ctx->h[7];
}

#endif