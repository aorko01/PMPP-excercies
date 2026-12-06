
#include<iostream>
#include<vector>
#include<chrono>

using namespace std;

#define row1 1024
#define col1 1024
#define row2 1024
#define col2 1024
#define Block_dim 16

__global__ void Matmul(float* A, float* B, float* C)
{
    int curr_col = blockIdx.x * blockDim.x + threadIdx.x;
    int curr_row = blockIdx.y * blockDim.y + threadIdx.y;

    if(curr_row < row1 && curr_col < col2)
    {
        float sum = 0.0f;

        for(int i = 0; i < col1; i++)
        {
            sum += A[curr_row * col1 + i] *
                   B[i * col2 + curr_col];
        }

        C[curr_row * col2 + curr_col] = sum;
    }
}

int main()
{
    if(col1 != row2)
    {
        printf("Multiplication not possible\n");
        exit(0);
    }

    size_t size1 = row1 * col1 * sizeof(float);
    size_t size2 = row2 * col2 * sizeof(float);
    size_t size3 = row1 * col2 * sizeof(float);

    float* h_A = (float*)malloc(size1);
    float* h_B = (float*)malloc(size2);
    float* h_C = (float*)malloc(size3);
    float* h_C_cpu = (float*)malloc(size3);


    for(int i = 0; i < row1; i++)
    {
        for(int j = 0; j < col1; j++)
        {
            h_A[i * col1 + j] = i + j + 2.0f;
        }
    }

    for(int i = 0; i < row2; i++)
    {
        for(int j = 0; j < col2; j++)
        {
            h_B[i * col2 + j] = i + j + 2.0f;
        }
    }

    auto cpu_start = chrono::high_resolution_clock::now();

    for(int i = 0; i < row1; i++)
    {
        for(int j = 0; j < col2; j++)
        {
            float sum = 0.0f;

            for(int k = 0; k < col1; k++)
            {
                sum += h_A[i * col1 + k] *
                       h_B[k * col2 + j];
            }

            h_C_cpu[i * col2 + j] = sum;
        }
    }

    auto cpu_end = chrono::high_resolution_clock::now();

    double cpu_time = chrono::duration<double, milli>(
        cpu_end - cpu_start
    ).count();

    float *d_A, *d_B, *d_C;

    cudaMalloc((void**)&d_A, size1);
    cudaMalloc((void**)&d_B, size2);
    cudaMalloc((void**)&d_C, size3);

    cudaMemcpy(d_A, h_A, size1, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, size2, cudaMemcpyHostToDevice);

    dim3 blockDim(Block_dim, Block_dim);

    dim3 gridDim(
        (col2 + Block_dim - 1) / Block_dim,
        (row1 + Block_dim - 1) / Block_dim
    );

    // GPU kernel timing
    cudaEvent_t start, stop;

    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // // Warm-up launch 
    // Matmul<<<gridDim, blockDim>>>(d_A, d_B, d_C);
    // cudaDeviceSynchronize();

    // Actual timed launch
    cudaEventRecord(start);

    Matmul<<<gridDim, blockDim>>>(d_A, d_B, d_C);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float gpu_time = 0.0f;

    cudaEventElapsedTime(&gpu_time, start, stop);

    // Copy GPU result back to CPU
    cudaMemcpy(h_C, d_C, size3, cudaMemcpyDeviceToHost);

    // Print results
    printf("\nCUDA Result:\n");

    for(int i = 0; i < row1; i++)
    {
        for(int j = 0; j < col2; j++)
        {
            printf("%.2f ", h_C[i * col2 + j]);
        }
        printf("\n");
    }

    printf("\nCPU Result:\n");

    for(int i = 0; i < row1; i++)
    {
        for(int j = 0; j < col2; j++)
        {
            printf("%.2f ", h_C_cpu[i * col2 + j]);
        }
        printf("\n");
    }

    // Compare CPU and GPU results
    bool equal = true;
    float tolerance = 1e-5f;

    for(int i = 0; i < row1 * col2; i++)
    {
        if(fabs(h_C[i] - h_C_cpu[i]) > tolerance)
        {
            equal = false;

            printf(
                "Mismatch at index %d: GPU = %.6f, CPU = %.6f\n",
                i, h_C[i], h_C_cpu[i]
            );
        }
    }

    printf("\nCPU execution time: %.6f ms\n", cpu_time);
    printf("GPU kernel execution time: %.6f ms\n", gpu_time);

    if(equal)
        printf("\nSUCCESS: CPU and CUDA results match!\n");
    else
        printf("\nFAILURE: CPU and CUDA results do not match!\n");

    // Cleanup
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    free(h_A);
    free(h_B);
    free(h_C);
    free(h_C_cpu);

    return 0;
}
