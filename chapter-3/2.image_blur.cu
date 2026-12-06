#include <iostream>
#include <vector>
#include <opencv2/opencv.hpp>

using namespace std;

#define BLUR_SIZE 5

__global__ void image_to_blur(const unsigned char *d_image,
                                     unsigned char *output,
                                     int height, int width)
{
    int w = blockIdx.x * blockDim.x + threadIdx.x;
    int h = blockIdx.y * blockDim.y + threadIdx.y;

    if (h < height && w < width)
    {
        int pixel_val_1=0;
        int pixel_val_2=0;
        int pixel_val_3=0;

        int pixel_count=0;

        for(int i=-BLUR_SIZE;i<BLUR_SIZE+1;i++)
        {
            for(int j=-BLUR_SIZE;j<BLUR_SIZE+1;j++)
            {
                int col=w+i;
                int row=h+j;
                if(row>=0 && row<height && col>=0 && col<width)
                {
                    int pixel=row* width + col;
                    int idx=pixel*3;
                    pixel_val_1+=d_image[idx];
                    pixel_val_2+=d_image[idx+1];
                    pixel_val_3+=d_image[idx+2];
                    pixel_count++;
                }
            }
        }
        int pixel=h*width+w;
        int idx=pixel*3;
        output[idx]=(unsigned char)((float)pixel_val_1/pixel_count);
        output[idx+1]=(unsigned char)((float)pixel_val_2/pixel_count);
        output[idx+2]=(unsigned char)((float)pixel_val_3/pixel_count);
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
    size_t output_size = height * width * channels* sizeof(unsigned char);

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

    

    image_to_blur<<<gridDim, blockDim>>>(d_image, d_output, height, width);
    cudaDeviceSynchronize();

    cudaMemcpy(h_output, d_output, output_size, cudaMemcpyDeviceToHost);

    // Create 3-channel BGR OpenCV image
    cv::Mat blurred(height, width, CV_8UC3);

    // Copy pixel data
    memcpy(blurred.data, h_output, output_size);

    // Save blurred image
    cv::imwrite("blurred.jpg", blurred);

    delete[] h_output;
    cudaFree(d_image);
    cudaFree(d_output);

    return 0;
}
