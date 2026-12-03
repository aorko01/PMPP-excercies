#include <iostream>
#include <vector>
#include <opencv2/opencv.hpp>

using namespace std;

__global__ void convert_to_grayscale(const unsigned char *d_image,
                                     unsigned char *output,
                                     int height, int width)
{
    int w = blockIdx.x * blockDim.x + threadIdx.x;
    int h = blockIdx.y * blockDim.y + threadIdx.y;

    if (h < height && w < width)
    {
        int pixel = h * width + w;
        int idx = pixel * 3;
        output[pixel] = (unsigned char)(0.114f * d_image[idx]
                                      + 0.587f * d_image[idx + 1]
                                      + 0.299f * d_image[idx + 2]);
    }
}

int main()
{
    cv::Mat image = cv::imread("image.jpg", cv::IMREAD_COLOR);

    if (image.empty())
    {
        std::cerr << "Could not load image\n";
        return -1;
    }

    int width = image.cols;
    int height = image.rows;
    int channels = image.channels();

    printf("width %d\n", width);
    printf("height %d\n", height);

    // vector<vector<vector<unsigned char>>> img(
    //     height,
    //     vector<vector<unsigned char>>(
    //         width,
    //         vector<unsigned char>(3)));

    // for (int y = 0; y < height; y++)
    // {
    //     for (int x = 0; x < width; x++)
    //     {
    //         cv::Vec3b pixel = image.at<cv::Vec3b>(y, x);

    //         for (int c = 0; c < 3; c++)
    //         {
    //             img[y][x][c] = pixel[c];
    //         }
    //     }
    // }

    unsigned char *d_image;
    unsigned char *d_output;
    unsigned char *h_output;

    size_t size = height * width * channels * sizeof(unsigned char);
    size_t output_size = height * width * sizeof(unsigned char);

    cudaMalloc((void **)&d_image, size);
    cudaMalloc((void **)&d_output, output_size);

    h_output = new unsigned char[output_size];

    cudaMemcpy(
        d_image,
        image.data,
        size,
        cudaMemcpyHostToDevice);

    dim3 blockDim(32, 32);
    dim3 gridDim((width + 31) / 32, (height + 31) / 32);

    convert_to_grayscale<<<gridDim, blockDim>>>(d_image, d_output, height, width);
    cudaDeviceSynchronize();

    cudaMemcpy(h_output, d_output, output_size, cudaMemcpyDeviceToHost);

    // Create grayscale OpenCV image
    cv::Mat grayscale(height, width, CV_8UC1);

    // Copy pixel data
    memcpy(grayscale.data, h_output, output_size);

    // save
    // cv::imshow("Grayscale Image", grayscale);
    cv::imwrite("grayscale.jpg", grayscale);
    cv::waitKey(0);

    delete[] h_output;
    cudaFree(d_image);
    cudaFree(d_output);
}
