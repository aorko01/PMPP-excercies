#include <iostream>
#include <cuda_runtime.h>

__device__ void multiply(float *C,int N)
{
    int i = blockIdx.x* blockDim.x+ threadIdx.x;
    if(i<N)
        C[i]=C[i]*10;
}

__global__ void vec_add(const float *A, const float *B, float *C, int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N)
        C[i] = A[i] + B[i];

    // multiply(C, N);
    
}

int main()
{
    int n = 1 << 20;
    int size = n * sizeof(float);

    float *h_A = (float *)malloc(size);
    float *h_B = (float *)malloc(size);
    float *h_C = (float *)malloc(size);

    for (int i = 0; i < n; i++)
    {
        h_A[i] = i;
        h_B[i] = i;
    }

    float *d_A, *d_B, *d_C;
    cudaError_t  error1=cudaMalloc((void **)&d_A, size);
    cudaError_t error2=cudaMalloc((void **)&d_B, size);
    cudaError_t error3=cudaMalloc((void **)&d_C, size);
    if(error1!=cudaSuccess)
    {
        printf("%s in %s at line %d \n",cudaGetErrorString(error1),__FILE__,__LINE__);
        exit(EXIT_FAILURE);
    }

    cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_C, h_C, size, cudaMemcpyHostToDevice);

    int threadsPerBlock = 256;
    // int blocksPerGrid=ceil(n/threadsPerBlock*1.0);
    int blocksPerGrid = (n + threadsPerBlock - 1) / threadsPerBlock;

    vec_add<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, n);

    cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost);

    for (int i = 0; i < n; ++i)
    {
        if (fabs(h_C[i] - (h_A[i] + h_B[i])) > 1e-5)
        {
            fprintf(stderr, "Result verification failed at element %d!\n", i);
            exit(EXIT_FAILURE);
        }
    }
    printf("tests passed ");
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);


    free(h_A);
    free(h_B);
    free(h_C);

}