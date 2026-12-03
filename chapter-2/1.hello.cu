#include <cstdio>
#include <cuda_runtime.h>

__global__ void print_kernel()
{
    printf("Hello, World from GPU! %d\n", threadIdx.x);
}
int main()
{
    print_kernel<<<1, 256>>>();
    return cudaDeviceSynchronize();
}