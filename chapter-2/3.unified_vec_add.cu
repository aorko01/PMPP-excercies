#include <cstdio>
#include <cuda_runtime.h>
#include<iostream>

__global__ void vec_add(const float *A, const float *B, float *C, int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N)
        C[i] = A[i] + B[i];
}


int main()
{
    int N = 1<<20;
    float *A=nullptr, *B=nullptr, *C=nullptr;
    float *compare_result=(float*)malloc(sizeof(float)*N);
    
    //unified memory allocation . cuda manages the moving of the data between host and device memory.
    //expected to be slower than explicit memory management but easier to use.
    cudaMallocManaged(&A, sizeof(float)*N);
    cudaMallocManaged(&B, sizeof(float)*N);
    cudaMallocManaged(&C, sizeof(float)*N);

    for(int i=0;i<N;i++)
    {
        A[i]= static_cast<float>(i);
        B[i]= static_cast<float>(i);
        compare_result[i]=A[i]+B[i];
    }

    int blockSize = 256;
    int numBlocks = (N + blockSize - 1) / blockSize;

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    vec_add<<<numBlocks, blockSize>>>(A, B, C, N);
    cudaEventRecord(stop);
    cudaDeviceSynchronize();

    float elapsedMs = 0.0f;
    cudaEventElapsedTime(&elapsedMs, start, stop);
    std::cout << "Vector addition kernel time: " << elapsedMs << " ms" << std::endl;
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
     
    for(int i=0;i<N;i++)
    {
        if((C[i]-compare_result[i]) > 1e-6)
        {
            std::cout<<"Error at index "<<i<<": "<<C[i]<<" != "<<compare_result[i]<<std::endl;
            break;
        }
    }
    std::cout<<"Vector addition completed successfully!"<<std::endl;
    free(compare_result);
    cudaFree(A);
    cudaFree(B);
    cudaFree(C);
}