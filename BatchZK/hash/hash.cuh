#ifndef __HASH_CUH__
#define __HASH_CUH__

#include "cuda_hash_lib/sha256.cuh"
#include <stdio.h>
#include <cmath>


__device__ void hash_sha256_digest(sha256_digest_t *data1, sha256_digest_t *data2, sha256_digest_t *res){
    sha256_ctx_t ctx;
	cuda_sha256_init(&ctx, (u32*)data1, (u32*)data2);
    cuda_sha256_update_64(&ctx);
    cuda_sha256_final(&ctx, (u32*)res);
}

template<typename FieldT>
__device__ void hash_sha256_digest(FieldT *data1, FieldT *data2, sha256_digest_t *res){
    sha256_ctx_t ctx;
	cuda_sha256_init(&ctx, (u32*)data1, (u32*)data2);
    cuda_sha256_update_64(&ctx);
    cuda_sha256_final(&ctx, (u32*)res);
}

template<typename FieldT>
__device__ void hash_sha256_digest(FieldT *data1, FieldT *data2, FieldT *res){
    sha256_ctx_t ctx;
	cuda_sha256_init(&ctx, (u32*)data1, (u32*)data2);
    cuda_sha256_update_64(&ctx);
    cuda_sha256_final(&ctx, (u32*)res);
}

#endif 