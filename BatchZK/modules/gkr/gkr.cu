#include "../../fields/bigint.cuh"
#include "../../fields/fp_e.cuh"
#include <stdio.h>
#include <cmath>
#include "../../depends/libstl-cuda/vector.cuh"
#include "../../depends/libstl-cuda/algorithm.cuh"
#include <cooperative_groups.h>

#include <chrono>

using namespace cooperative_groups;

using namespace libff;


/* 初始化函数 */
__global__ void init_params() {
    gmp_init_allocator_();
    fp_e_init();
}

template<typename FieldT> 
__global__ void init_FieldT(FieldT *data){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    data[tid] = FieldT(0);
}

template<typename FieldT> 
__global__ void init_vector(libstl::vector<FieldT> *data){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    (*data)[tid] = FieldT(0);
}

template<typename FieldT> 
__global__ void init_vector_1(libstl::vector<FieldT> *data){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    (*data)[tid] = FieldT(1);
}

/* 指针修改 */
template<typename FieldT> 
__global__ void gpu_change_vector_pointer(libstl::vector<FieldT> *gpu_data, libstl::vector<FieldT> *data, size_t i){
    gpu_data[i].gv = data;
}

template<typename FieldT> 
__global__ void change_vector_pointer(libstl::vector<FieldT> *gpu_data, libstl::vector<FieldT> *data, size_t i){
    gpu_data[i].gv = data;
}

template<typename FieldT> 
__global__ void change_FieldT_pointer(FieldT **gpu_data, FieldT *data, size_t i){
    gpu_data[i] = data;
} 

/* 测试函数 */
__global__ void test0(){
    printf("--------------------------\n");
}

template<typename FieldT> 
__global__ void test1(libstl::vector<FieldT> *data){
    printf("%lu\n", (*data)[0].as_ulong());
    printf("%lu\n", (*data)[1].as_ulong());
    printf("%lu\n", (*data)[2].as_ulong());
    printf("%lu\n", (*data)[3].as_ulong());
}

template<typename FieldT> 
__global__ void test2(FieldT *data){
    printf("%lu\n", data[0].as_ulong());
    // printf("%lu\n", data[1].as_ulong());
    // printf("%lu\n", data[2].as_ulong());
    // printf("%lu\n", data[3].as_ulong());
}

template<typename FieldT> 
__global__ void gpu_create_data(libstl::vector<FieldT> *data){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    (*data)[tid] = FieldT(tid);
}

template<typename FieldT> 
__global__ void gpu_copy_data(libstl::vector<FieldT> *dst, libstl::vector<FieldT> *source){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    (*dst)[tid] = (*source)[tid];
}

/* cpu内存 */
struct cpu_mem{
    unsigned char data[32];
};


void time_start(cudaEvent_t start){
    cudaEventRecord(start, 0);
}

void time_stop(cudaEvent_t start, cudaEvent_t stop){
    cudaEventRecord(stop, 0);
    cudaEventSynchronize( stop );
    float   elapsedTime;
    cudaEventElapsedTime( &elapsedTime,start, stop ) ;
    printf( "Time to generate:  %3.3f ms\n", elapsedTime );
}


#include "other/item.cuh"
#include "other/poly.cuh"
#include "prover/sumcheck_prover.cuh"
#include "verifier/sumcheck_verifier.cuh"
#include "prover/gkr_prover.cuh"
#include "verifier/gkr_verifier.cuh"


template<typename FieldT> 
__global__ void gpu_cal_next_data(libstl::vector<FieldT> *source, libstl::vector<FieldT> *target, size_t matrix_len){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t line = tid / matrix_len;
    size_t row = tid % matrix_len;

    size_t add_x_line = line;
    size_t add_x_row = row;

    size_t add_y_line = matrix_len-line-1;
    size_t add_y_row = matrix_len-row-1;

    size_t mul_x_line = line;
    size_t mul_x_row = matrix_len-row-1;

    size_t mul_y_line = matrix_len-line-1;
    size_t mul_y_row = row;

    (*target)[tid] += (*source)[add_x_line * matrix_len + add_x_row];
    (*target)[tid] += (*source)[add_y_line * matrix_len + add_y_row];
    (*target)[tid] += (*source)[mul_x_line * matrix_len + mul_x_row] * (*source)[mul_y_line * matrix_len + mul_y_row];
}

/* sumcheck协议 */
template<typename FieldT>
void sumcheck_phase_one(gkr_prover<FieldT> gkr_p, gkr_verifier<FieldT> gkr_v, size_t i){
    size_t item_num = 3;  
    size_t exp[item_num] = {2, 2, 1};

    libstl::vector<FieldT> *data_sumcheck_0;
    libstl::vector<FieldT> *data_sumcheck_1;
    libstl::vector<FieldT> *data_sumcheck_2;
    data_sumcheck_0 = new libstl::vector<FieldT>[exp[0]];
    data_sumcheck_0[0] = gkr_p.prover_module[i-1].mul_g_V_y;   
    data_sumcheck_0[1] = gkr_p.prover_module[i-1].data1;   

    data_sumcheck_1 = new libstl::vector<FieldT>[exp[1]];
    data_sumcheck_1[0] = gkr_p.prover_module[i-1].add_g;   
    data_sumcheck_1[1] = gkr_p.prover_module[i-1].data1;

    data_sumcheck_2 = new libstl::vector<FieldT>[exp[2]];
    data_sumcheck_2[0] = gkr_p.prover_module[i-1].add_g_V_y;  

    // 定义items
    Item<FieldT> items[item_num];
    for(size_t k=0;k<item_num;k++){
        new (&items[k]) Item<FieldT>(exp[k], gkr_p.prover_module[k-1].data_cur_n);
    }

    items[0].read_data(data_sumcheck_0);
    items[1].read_data(data_sumcheck_1);
    items[2].read_data(data_sumcheck_2);

    // sumcheck具体过程
    FieldT *rv = gkr_v.verifier_module[i-1].sumcheck_v[0].generate_random_value();     // 0.038 ms

    gkr_p.prover_module[i-1].sumcheck_p[0].read_data(items); 
    FieldT **res = gkr_p.prover_module[i-1].sumcheck_p[0].cal_poly(rv);   // 1.418 ms 


    FieldT *V_u = gkr_p.prover_module[i-1].get_V_u();   // 0.004 ms

}


template<typename FieldT>
void sumcheck_phase_two(gkr_prover<FieldT> gkr_p, gkr_verifier<FieldT> gkr_v, size_t i){
    size_t item_num = 3;  
    size_t exp[item_num] = {2, 2, 1};

    libstl::vector<FieldT> *data_sumcheck_0;
    libstl::vector<FieldT> *data_sumcheck_1;
    libstl::vector<FieldT> *data_sumcheck_2;
    data_sumcheck_0 = new libstl::vector<FieldT>[exp[0]];
    data_sumcheck_0[0] = gkr_p.prover_module[i-1].mul_g_V_u;   
    data_sumcheck_0[1] = gkr_p.prover_module[i-1].data2;   

    data_sumcheck_1 = new libstl::vector<FieldT>[exp[1]];
    data_sumcheck_1[0] = gkr_p.prover_module[i-1].add_g_u;   
    data_sumcheck_1[1] = gkr_p.prover_module[i-1].data2;

    data_sumcheck_2 = new libstl::vector<FieldT>[exp[2]];
    data_sumcheck_2[0] = gkr_p.prover_module[i-1].add_g_V_u;  

    // 定义items
    Item<FieldT> items[item_num];
    for(size_t k=0;k<item_num;k++){
        new (&items[k]) Item<FieldT>(exp[k], gkr_p.prover_module[k-1].data_cur_n);
    }

    items[0].read_data(data_sumcheck_0);
    items[1].read_data(data_sumcheck_1);
    items[2].read_data(data_sumcheck_2);

    // sumcheck具体过程
    FieldT *rv = gkr_v.verifier_module[i-1].sumcheck_v[1].generate_random_value();   // 0.038 ms

    gkr_p.prover_module[i-1].sumcheck_p[1].read_data(items); 
    FieldT **res = gkr_p.prover_module[i-1].sumcheck_p[1].cal_poly(rv);   // 1.334 ms

    gkr_p.prover_module[i-1].read_g_v_once();   // 0.650 ms
}


/* gkr协议 */
template<typename FieldT>
void gkr_protocol(gkr_prover<FieldT> gkr_p, gkr_verifier<FieldT> gkr_v){
    size_t sumcheck_num = gkr_p.data_num-1;
    for(size_t i=sumcheck_num;i>0;i--){
        if(i==sumcheck_num){   // 第一次sumcheck
            FieldT *g0 = gkr_v.verifier_module[i-1].gen_g0();   // 
            gkr_p.prover_module[i-1].read_g0(g0);   // 
            gkr_p.prover_module[i-1].phase_one_first();   // 0.630 ms
            sumcheck_phase_one(gkr_p, gkr_v, i);   // 1.4
            gkr_p.prover_module[i-1].phase_two_first();   // 1.015 ms
            sumcheck_phase_two(gkr_p, gkr_v, i);   // 7.814 ms

        }
    }
}


template<typename FieldT>
void data_transform(libstl::vector<FieldT> *data1, libstl::vector<FieldT> *data2, cpu_mem **cpu_data1, cpu_mem **cpu_data2, size_t n, size_t data_num, cudaStream_t *stream){
    size_t total_num = 1 << n;
    for(size_t i=0;i<data_num;i++){
        cudaMemcpyAsync(data1[i]._data, cpu_data1[i], total_num * sizeof(cpu_mem), cudaMemcpyHostToDevice, *stream);
        cudaMemcpyAsync(data2[i]._data, cpu_data2[i], total_num * sizeof(cpu_mem), cudaMemcpyHostToDevice, *stream);
    }
}


int main(){
    // init 
    size_t init_size = 1024 * 1024 * 1024;
    void* mem;
    if( cudaMalloc( (void**)&mem, 1*init_size ) != cudaSuccess) printf("device malloc error!\n");
    libstl::initAllocator(mem, 1*init_size);

    init_params<<<1,1>>>();

    size_t matrix_len = 1 << 10;
    size_t n = 20;
    size_t cal_count = 3;   // 计算3次
    size_t data_num = cal_count + 1;  // 数据的数量
    size_t *data_n;
    data_n = (size_t *)malloc(data_num * sizeof(size_t));
    for(size_t i=0;i<data_num;i++){
        data_n[i] = 20;
    }

    // 生成数据
    libstl::vector<Fp_e_model> *data1;
    libstl::vector<Fp_e_model> *data2;
    size_t total_num = 1 << n;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;

    // 产生数据
    data1 = new libstl::vector<Fp_e_model>[data_num];
    data2 = new libstl::vector<Fp_e_model>[data_num];
    for(size_t i=0;i<data_num;i++){
        new (&data1[i]) libstl::vector<Fp_e_model>(total_num);
        new (&data2[i]) libstl::vector<Fp_e_model>(total_num);
    }

    gpu_create_data<<<block_num, thread_num>>>(data1[0].gv);
    gpu_create_data<<<block_num, thread_num>>>(data2[0].gv);
    for(size_t i=0;i<cal_count;i++){
        gpu_cal_next_data<<<block_num, thread_num>>>(data1[i].gv, data1[i+1].gv, matrix_len);
        gpu_cal_next_data<<<block_num, thread_num>>>(data2[i].gv, data2[i+1].gv, matrix_len);
    }

    cpu_mem *cpu_data1;  
    cpu_mem *cpu_data2;
    libstl::vector<Fp_e_model> gpu_data1;
    libstl::vector<Fp_e_model> gpu_data2;

    total_num = 7 * (1<<(n-1));
    cudaHostAlloc((void**)&cpu_data1, total_num * sizeof(cpu_mem), cudaHostAllocDefault);
    new (&gpu_data1) libstl::vector<Fp_e_model>(total_num);

    total_num = 9 * (1<<(n-1));
    cudaHostAlloc((void**)&cpu_data2, total_num * sizeof(cpu_mem), cudaHostAllocDefault);
    new (&gpu_data2) libstl::vector<Fp_e_model>(total_num);

    cudaStream_t stream_cal;
    cudaStream_t stream_host_to_dev;
    cudaStream_t stream_dev_to_host;
    cudaStreamCreate(&stream_cal);
    cudaStreamCreate(&stream_host_to_dev);
    cudaStreamCreate(&stream_dev_to_host);

    /* 定义gkr的P和V的实例 */
    gkr_prover<Fp_e_model> gkr_p(data_num, data_n, &stream_cal, &stream_host_to_dev, &stream_dev_to_host);
    gkr_verifier<Fp_e_model> gkr_v(data_num, data_n, &stream_cal, &stream_host_to_dev, &stream_dev_to_host);

    size_t count = 200;
    for(size_t i=0;i<count;i++){
        test0<<<1,1>>>();

        cudaEvent_t     start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
        float   elapsedTime;
        cudaEventRecord(start, 0);

        gkr_p.read_data(data1, data2);
        gkr_v.read_data(data1[0], data2[data_num-1]);   // 0.6ms

        gkr_protocol(gkr_p, gkr_v);   // 4.8ms

        cudaEventRecord(stop, 0);
        cudaEventSynchronize( stop );
        cudaEventElapsedTime( &elapsedTime,start, stop ) ;
        printf( "Time:  %3.3f ms\n", elapsedTime );

        cudaStreamSynchronize(stream_cal);
        cudaStreamSynchronize(stream_dev_to_host);
        cudaStreamSynchronize(stream_host_to_dev);
    }
    cudaDeviceReset();

}