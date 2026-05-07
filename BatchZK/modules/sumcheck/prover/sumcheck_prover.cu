#include "sumcheck_prover.cuh"

/* 构造函数 */

template<typename FieldT> 
sumcheck_prover<FieldT>::sumcheck_prover(size_t item_num, size_t exp[], size_t n, size_t max_exp, cudaStream_t stream_cal, cudaStream_t stream_host_to_dev, cudaStream_t stream_dev_to_host){
    this->n = n;
    this->item_num = item_num;
    this->prover_module = new sumcheck_prover_module<FieldT>[item_num];
    this->max_exp = max_exp;

    size_t i = 0;
    for(i=0;i<item_num;i++){
        new (&prover_module[i]) sumcheck_prover_module<FieldT>(exp[i], n, max_exp, stream_cal, stream_host_to_dev, stream_dev_to_host);
    }

    res = (FieldT **)malloc((max_exp+1) * sizeof(FieldT *));
    cudaMalloc((void**)&gpu_res, n * sizeof(FieldT *));
    for(i=0;i<max_exp+1;i++){
        cudaMalloc((void**)&res[i], n * sizeof(FieldT));
        init_FieldT<<<1, n>>>(res[i]);
        change_FieldT_pointer<<<1,1>>>(gpu_res, res[i], i);
    }

    this->stream_cal = stream_cal;
    this->stream_host_to_dev = stream_host_to_dev;
    this->stream_dev_to_host = stream_dev_to_host;

    
}

/* 读数据 */
template<typename FieldT> 
void sumcheck_prover<FieldT>::read_data(Item<FieldT> items[]){
    size_t i = 0;
    for(i=0;i<item_num;i++){
        prover_module[i].read_data(items[i]);
    }
}


template<typename FieldT> 
__global__ void gpu_combine_res(FieldT *dst, FieldT *source){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    dst[tid] = dst[tid]+source[tid];
}

template<typename FieldT> 
FieldT **sumcheck_prover<FieldT>::cal_poly(FieldT *rv){
    // 计算对半和
    size_t i = 0;
    size_t j = 0;

    for(i=0;i<item_num;i++){   // 18ms
        prover_module[i].cal_poly(rv);
    }

    //构造多项式
    // for(i=0;i<max_exp+1;i++){
    //     init_FieldT<<<1, n, 0, stream_cal>>>(res[i]);
    // }
    // for(i=0;i<item_num;i++){
    //     for(j=0;j<max_exp+1;j++){
    //         gpu_combine_res<<<1, n, 0, stream_cal>>>(res[j], prover_module[i].res[j]);
    //     }
    // }
    return gpu_res;

}


/* ---------------------------------------- */
/*              下面是module                */
/* ---------------------------------------- */

/* 构造函数 */
template<typename FieldT> 
__global__ void change_vector_pointer(libstl::vector<FieldT> *gpu_data, libstl::vector<FieldT> *data, size_t i){
    gpu_data[i].gv = data;
}


template<typename FieldT> 
sumcheck_prover_module<FieldT>::sumcheck_prover_module(size_t exp, size_t n, size_t max_exp, cudaStream_t stream_cal, cudaStream_t stream_host_to_dev, cudaStream_t stream_dev_to_host){
    // cudaStreamCreate(&stream_cal);
    // cudaStreamCreate(&stream_host_to_dev);
    // cudaStreamCreate(&stream_dev_to_host);
    this->stream_cal = stream_cal;
    this->stream_host_to_dev = stream_host_to_dev;
    this->stream_dev_to_host = stream_dev_to_host;

    this->n = n;
    this->exp = exp;
    this->max_exp = max_exp;
    this->data0 = new libstl::vector<FieldT>[exp];
    this->data1 = new libstl::vector<FieldT>[exp];
    this->data_seg = new libstl::vector<FieldT>[max_exp+1];
    this->now = 0;
    size_t i = 0;

    size_t total_num = 1<<n;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    
    for(i=0;i<exp;i++){
        new (&this->data0[i]) libstl::vector<FieldT>(total_num);
        init_vector<<<block_num, thread_num>>>(this->data0[i].gv);
        new (&this->data1[i]) libstl::vector<FieldT>(total_num);
        init_vector<<<block_num, thread_num>>>(this->data1[i].gv);
    }

    total_num = 1 << n;
    thread_num = 32;
    block_num = total_num / thread_num;

    for(i=0;i<max_exp+1;i++){
        new (&this->data_seg[i]) libstl::vector<FieldT>(total_num);
        init_vector_1<<<block_num, thread_num>>>(this->data_seg[i].gv);
    }

    cudaMalloc((void**)&this->gpu_data0, exp * sizeof(libstl::vector<FieldT>));
    cudaMalloc((void**)&this->gpu_data1, exp * sizeof(libstl::vector<FieldT>));
    cudaMalloc((void**)&this->gpu_data_seg, (max_exp+1) * sizeof(libstl::vector<FieldT>));
    for(i=0;i<exp;i++){
        change_vector_pointer<<<1,1>>>(this->gpu_data0, this->data0[i].gv, i);
    }
    for(i=0;i<exp;i++){
        change_vector_pointer<<<1,1>>>(this->gpu_data1, this->data1[i].gv, i);
    }
    for(i=0;i<max_exp+1;i++){
        change_vector_pointer<<<1,1>>>(this->gpu_data_seg, this->data_seg[i].gv, i);
    }
    
    res = (FieldT **)malloc((max_exp+1) * sizeof(FieldT *));
    cudaMalloc((void**)&this->gpu_res, (max_exp+1) * sizeof(FieldT *));
    for(i=0;i<max_exp+1;i++){
        cudaMalloc((void**)&res[i], n * sizeof(FieldT));
        init_FieldT<<<1, n>>>(res[i]);
        change_FieldT_pointer<<<1,1>>>(gpu_res, res[i], i);
    }
    new_data = new libstl::vector<FieldT>[exp];
    cudaMalloc((void**)&this->gpu_new_data, exp * sizeof(libstl::vector<FieldT>));

    // total_num = 1 << n;
    // cpu_data = (cpu_mem **)malloc(n * sizeof(cpu_mem *));
    // for(i=0;i<n;i++){
    //     cudaHostAlloc( (void**)&cpu_data[i], exp * total_num * sizeof(cpu_mem), cudaHostAllocDefault );
    //     // cpu_data[i] =  (cpu_mem *)malloc(exp * total_num * sizeof(cpu_mem));
    // }

    place = 0;
}

/* 读取数据 */

template<typename FieldT> 
__global__ void gpu_read_vector(libstl::vector<FieldT> *dst, libstl::vector<FieldT> *source){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    (*dst)[tid] = (*source)[tid];
}


template<typename FieldT> 
void sumcheck_prover_module<FieldT>::read_data(Item<FieldT> items){
    /* 读取数据 */
    size_t total_num = 1 << n;
    size_t thread_num = 32;
    size_t block_num = total_num / thread_num;
    size_t i = 0;
    // size_t offset = 0;
    // for(i=0;i<exp;i++){
    //     offset = i * (1 << n);
    //     cudaMemcpyAsync(cpu_data[place] + offset, items.data[i]._data, total_num * sizeof(cpu_mem), cudaMemcpyDeviceToHost, stream_dev_to_host);
    // }
    // place++;
    // place %= n;

    if(now==0){
        data = data0;
        data_next = data1;
        gpu_data = gpu_data0;
        gpu_data_next = gpu_data1;
    }else{
        data = data1;
        data_next = data0;
        gpu_data = gpu_data1;
        gpu_data_next = gpu_data0;
    }
    now = 1 - now;
    new_data = items.data;
    for(i=0;i<exp;i++){
        change_vector_pointer<<<1,1,0,stream_cal>>>(gpu_new_data, new_data[i].gv, i);
        // gpu_read_vector<<<block_num, thread_num>>>(data[i].gv, items.data[i].gv);
        // test1<<<1,1>>>(new_data[i].gv);
    }
    
    
}


__device__ void cal_from_to(int *from, int *to, int thread_idx){
    while(1){
        if(thread_idx < to[0]){
            break;
        }else{
            int gap = (to[0] - from[0])/2;
            if(gap!=0){
                from[0] = to[0];
                to[0] += gap;
            }else{
                break;
            }
        }
        
    }
}

template<typename FieldT> 
__device__ void updata_res_special(int from, int to, int thread_idx, int level, FieldT *data, FieldT *res){
    int num = to - from;
    for (unsigned int s=num/2; s>0; s>>=1) {
        if(thread_idx < from + s){
            data[thread_idx] = data[thread_idx]+data[thread_idx + s];
        }
        // __syncthreads();
    }
    if(thread_idx==from){
        res[level] = data[thread_idx];
    }
}

template<typename FieldT> 
__device__ void cal_data_seg(size_t num, FieldT *data, int thread_idx, libstl::vector<FieldT> *gpu_data_seg, int block_idx, int idx){
    for (unsigned int s=num/2; s>0; s>>=1) {
        if (thread_idx < s) {
            data[thread_idx] = data[thread_idx] + data[thread_idx + s];
        }
        __syncthreads();
    }
    if(thread_idx == 0){
        (*(gpu_data_seg[idx].gv))[block_idx] = data[0];
    }
}

// 计算多项式
template<typename FieldT> 
__global__ void gpu_write_data_to_seg(libstl::vector<FieldT> *gpu_data_seg, libstl::vector<FieldT> *gpu_data, libstl::vector<FieldT> *gpu_new_data, size_t exp, size_t max_exp, size_t n, libstl::vector<FieldT> *gpu_data_next, FieldT *rv, FieldT **gpu_res){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    int thread_idx = threadIdx.x;
    int block_idx = blockIdx.x;
    size_t max_block_num = (1 << (n-7)) - 1; 
    size_t num = 1 << (n-1);   // n=19  num=2^18
    size_t inner = tid;
    int level = 0;
    size_t start = 0;
    size_t gap = 1 << (n-1);
    size_t next_place = 0;
    size_t n_place0 = 0;
    size_t n_place1 = 0;
    size_t n_next_place = 0;
    while((tid >= num) && (level < n)){
        level ++;
        if(level==n){
            n_place0 = start + 4;
            n_place1 = start + 5;
            n_next_place = start + 6;
            break;
        }
        num += 1 << (n-1-level);
        gap = 1 << (n-1-level);
        if(level==1){
            start = 0;
        }else{
            start += 1 << (n+2-level);
        }
        inner -= 1 << (n-level);
        next_place += 1 << (n+1-level);
    }
    FieldT r = rv[level];
    size_t place0 = inner + start;
    size_t place1 = place0 + gap;
    size_t place2 = place1 + gap;
    size_t place3 = place2 + gap;
    size_t next_place0 = next_place + inner;
    size_t next_place1 = next_place + inner + gap;

    if(level < n){
        if(max_exp == 2){
            FieldT t0, t1, t2, t3, t4, t5;
            for(size_t i=0; i<exp; i++){
                FieldT f0 = FieldT::zero(); 
                FieldT f1 = FieldT::zero(); 
                FieldT f2 = FieldT::zero(); 
                FieldT f3 = FieldT::zero(); 
                FieldT f4 = FieldT::zero(); 
                FieldT f5 = FieldT::zero(); 
                if(level==0){
                    f0 = (*(gpu_new_data[i].gv))[place0];
                    f1 = (*(gpu_new_data[i].gv))[place1];
                    f2 = (*(gpu_new_data[i].gv))[place2];
                    f3 = (*(gpu_new_data[i].gv))[place3];
                }else{
                    f0 = (*(gpu_data[i].gv))[place0];
                    f1 = (*(gpu_data[i].gv))[place1];
                    f2 = (*(gpu_data[i].gv))[place2];
                    f3 = (*(gpu_data[i].gv))[place3];
                }
                f4 = f2 + f2 - f0;
                f5 = f3 + f3 - f1;
                (*(gpu_data_next[i].gv))[next_place0] = f0 + r * (f2 - f0); 
                (*(gpu_data_next[i].gv))[next_place1] = f1 + r * (f3 - f1); 
                if(i == 0){
                    t0 = f0; t1 = f1; t2 = f2; t3 = f3; t4 = f4; t5 = f5;
                }else{
                    t0 = t0 * f0; t1 = t1*f1; t2 = t2*f2; t3 = t3*f3; t4 = t4*f4; t5 = t5*f5;
                }
            }
            __shared__ FieldT sdata0[128];
            __shared__ FieldT sdata1[128];
            __shared__ FieldT sdata2[128];
            sdata0[thread_idx] = t0 + t1;
            sdata1[thread_idx] = t2 + t3;
            sdata2[thread_idx] = t4 + t5;
            __syncthreads();
            if(block_idx != max_block_num){
                cal_data_seg(blockDim.x, sdata0, thread_idx, gpu_data_seg, block_idx, 0);
                cal_data_seg(blockDim.x, sdata1, thread_idx, gpu_data_seg, block_idx, 1);
                cal_data_seg(blockDim.x, sdata2, thread_idx, gpu_data_seg, block_idx, 2);
            }else{
                int from = 0;
                int to = blockDim.x/2;
                cal_from_to(&from, &to, thread_idx);
                updata_res_special(from, to, thread_idx, level, sdata0, gpu_res[0]);
                updata_res_special(from, to, thread_idx, level, sdata1, gpu_res[1]);
                updata_res_special(from, to, thread_idx, level, sdata2, gpu_res[2]);
            }
        }
        else if(max_exp == 1){
            FieldT t0, t1, t2, t3;
            for(size_t i=0; i<exp; i++){
                FieldT f0 = FieldT::zero(); 
                FieldT f1 = FieldT::zero(); 
                FieldT f2 = FieldT::zero(); 
                FieldT f3 = FieldT::zero(); 
                if(level==0){
                    f0 = (*(gpu_new_data[i].gv))[place0];
                    f1 = (*(gpu_new_data[i].gv))[place1];
                    f2 = (*(gpu_new_data[i].gv))[place2];
                    f3 = (*(gpu_new_data[i].gv))[place3];
                }else{
                    f0 = (*(gpu_data[i].gv))[place0];
                    f1 = (*(gpu_data[i].gv))[place1];
                    f2 = (*(gpu_data[i].gv))[place2];
                    f3 = (*(gpu_data[i].gv))[place3];
                }
                (*(gpu_data_next[i].gv))[next_place0] = f0 + r * (f2 - f0); 
                (*(gpu_data_next[i].gv))[next_place1] = f1 + r * (f3 - f1); 
                if(i == 0){
                    t0 = f0; t1 = f1; t2 = f2; t3 = f3;
                }
            }
            __shared__ FieldT sdata0[128];
            __shared__ FieldT sdata1[128];
            sdata0[thread_idx] = t0 + t1;
            sdata1[thread_idx] = t2 + t3;
            __syncthreads();
            if(block_idx != max_block_num){
                cal_data_seg(blockDim.x, sdata0, thread_idx, gpu_data_seg, block_idx, 0);
                cal_data_seg(blockDim.x, sdata1, thread_idx, gpu_data_seg, block_idx, 1);
            }else{
                int from = 0;
                int to = blockDim.x/2;
                cal_from_to(&from, &to, thread_idx);
                updata_res_special(from, to, thread_idx, level, sdata0, gpu_res[0]);
                updata_res_special(from, to, thread_idx, level, sdata1, gpu_res[1]);
            }
        }   
    }
    else{
        if(max_exp==2){
            FieldT t0, t1, t2;
            for(size_t i=0; i<exp; i++){
                FieldT f0 = (*(gpu_data[i].gv))[n_place0];
                FieldT f1 = (*(gpu_data[i].gv))[n_place1];
                FieldT f2 = f1 + f1 - f0;
                (*(gpu_data_next[i].gv))[n_next_place] = f0 + r * (f1 - f0); 
                if(i == 0){
                    t0 = f0; t1 = f1; t2 = f2;
                }else{
                    t0 = t0*f0; t1 = t1*f1; t2 = t2*f2;
                }
            }
            gpu_res[0][level] = t0;
            gpu_res[1][level] = t1;
            gpu_res[2][level] = t2;
        }
        else if(max_exp==1){
            FieldT t0, t1;
            for(size_t i=0; i<exp; i++){
                FieldT f0 = (*(gpu_data[i].gv))[n_place0];
                FieldT f1 = (*(gpu_data[i].gv))[n_place1];
                (*(gpu_data_next[i].gv))[n_next_place] = f0 + r * (f1 - f0); 
                if(i == 0){
                    t0 = f0; t1 = f1;
                }
            }
            gpu_res[0][level] = t0;
            gpu_res[1][level] = t1;
        }
    }
}


template<typename FieldT> 
__global__ void gpu_cal_sum(libstl::vector<FieldT> *gpu_data_seg, size_t max_exp, int n, FieldT **gpu_res){
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    int thread_idx = threadIdx.x;
    int block_idx = blockIdx.x;
    size_t max_block_num = 0;
    if(blockDim.x == 1 << 7){
        max_block_num = (1 << (n-7)) - 1; 
    }else{
        max_block_num = 0;
    }
    size_t i = 0;
    size_t id = tid;
    size_t num = 1 << (n-1);   // 2^19
    int level = 0;
    size_t inner = tid;
    size_t gap = 1 << (n-1);
    size_t start = 0;
    size_t n_place = 0;
    while((id >= num) && level < n){
        level ++;
        if(level==n){
            n_place = start + 2;
            break;
        }
        num += 1 << (n-1-level);
        gap = 1 << (n-1-level);
        start += 1 << (n+1-level);
        inner -= 1 << (n-level);
    }
    size_t place0 = inner + start;
    size_t place1 = place0 + gap;
    if(level<n){
        if(max_exp == 2){
            __shared__ FieldT sdata0[128];
            __shared__ FieldT sdata1[128];
            __shared__ FieldT sdata2[128];
            sdata0[thread_idx] = (*(gpu_data_seg[0].gv))[place0] + (*(gpu_data_seg[0].gv))[place1];
            sdata1[thread_idx] = (*(gpu_data_seg[1].gv))[place0] + (*(gpu_data_seg[1].gv))[place1];
            sdata2[thread_idx] = (*(gpu_data_seg[2].gv))[place0] + (*(gpu_data_seg[2].gv))[place1];
            __syncthreads();
            if(block_idx != max_block_num){
                cal_data_seg(blockDim.x, sdata0, thread_idx, gpu_data_seg, block_idx, 0);
                cal_data_seg(blockDim.x, sdata1, thread_idx, gpu_data_seg, block_idx, 1);
                cal_data_seg(blockDim.x, sdata2, thread_idx, gpu_data_seg, block_idx, 2);
            }else{
                int from = 0;
                int to = blockDim.x/2;
                cal_from_to(&from, &to, thread_idx);
                updata_res_special(from, to, thread_idx, level, sdata0, gpu_res[0]);
                updata_res_special(from, to, thread_idx, level, sdata1, gpu_res[1]);
                updata_res_special(from, to, thread_idx, level, sdata2, gpu_res[2]);
            }
        }else if(max_exp == 1){
            __shared__ FieldT sdata0[128];
            __shared__ FieldT sdata1[128];
            sdata0[thread_idx] = (*(gpu_data_seg[0].gv))[place0] + (*(gpu_data_seg[0].gv))[place1];
            sdata1[thread_idx] = (*(gpu_data_seg[1].gv))[place0] + (*(gpu_data_seg[1].gv))[place1];
            __syncthreads();
            if(block_idx != max_block_num){
                cal_data_seg(blockDim.x, sdata0, thread_idx, gpu_data_seg, block_idx, 0);
                cal_data_seg(blockDim.x, sdata1, thread_idx, gpu_data_seg, block_idx, 1);
            }else{
                int from = 0;
                int to = blockDim.x/2;
                cal_from_to(&from, &to, thread_idx);
                updata_res_special(from, to, thread_idx, level, sdata0, gpu_res[0]);
                updata_res_special(from, to, thread_idx, level, sdata1, gpu_res[1]);
            }
        }
    }else{
        if(max_exp == 2){
            gpu_res[0][level] = (*(gpu_data_seg[0].gv))[n_place];
            gpu_res[1][level] = (*(gpu_data_seg[1].gv))[n_place];
            gpu_res[2][level] = (*(gpu_data_seg[2].gv))[n_place];
        }else if(max_exp == 1){
            // printf("%d\n", level);
            gpu_res[0][level] = (*(gpu_data_seg[0].gv))[n_place];
            gpu_res[1][level] = (*(gpu_data_seg[1].gv))[n_place];
        }
    }
}


template<typename FieldT> 
void sumcheck_prover_module<FieldT>::cal_poly(FieldT *rv){  
    // 将data写入data_seg
    size_t total_num = 1 << (n-1);
    size_t thread_num = 1 << 7;
    size_t block_num = total_num / thread_num;

    // cudaEvent_t     start, stop;
    // cudaEventCreate( &start );
    // cudaEventCreate( &stop );
    // cudaEventRecord(start, 0);

    /* 加法 */
    gpu_write_data_to_seg<<<block_num, thread_num,0,stream_cal>>>(gpu_data_seg, gpu_data, gpu_new_data, exp, max_exp, n-1, gpu_data_next, rv, gpu_res); 
    // cudaEventRecord(stop, 0);
    // cudaEventSynchronize( stop );
    // float   elapsedTime;
    // cudaEventElapsedTime( &elapsedTime,start, stop ) ;
    // printf( "data to seg Time:  %3.3f ms\n", elapsedTime );

    // cudaEventRecord(start, 0);
    
    for(int i = n-8;i>0;i-=7){
        i -= 1;
        total_num = 1 << i;
        thread_num = 1 << 7;
        block_num = total_num / thread_num;
        if(block_num==0){
            block_num = 1;
            thread_num = total_num;
        }
        gpu_cal_sum<<<block_num, thread_num,0,stream_cal>>>(gpu_data_seg, max_exp, i, gpu_res);
    }
    

    // cudaEventRecord(stop, 0);
    // cudaEventSynchronize( stop );
    // cudaEventElapsedTime( &elapsedTime,start, stop ) ;
    // printf( "cal sum Time:  %3.3f ms\n", elapsedTime );

    // 求和   2.3ms
    // size_t offset = 0;
    // size_t len = 1 << (n-1);
    // size_t bytes = 0;
    // void* storage = libstl::alg_sum(res[0], data_seg[0], bytes, len, offset, stream_cal);
    // for(size_t i=0;i<n;i++){
    //     len = 1 << (n-1-i);
    //     for(size_t j=0;j<max_exp+1;j++){
    //         libstl::alg_sum(res[j] + i, data_seg[j], storage, bytes, len, offset, stream_cal);
    //     }
    //     offset += 1 << (n-1-i);
    // }


}



