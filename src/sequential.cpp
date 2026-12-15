// Low Pass Filter (blurring) - Sequential version
// Usage: sequential <input image> <output image> [kernel size]
#include <iostream>
#include <cstdlib>
#include <ctime>
#include "image.h"
#include "filter.h"
using namespace std;

int main(int argc, char** argv) {
    if (argc < 3) {
        cout << "Usage: sequential <input image> <output image> [kernel size]" << endl;
        return 1;
    }
    char* inputPath = argv[1];
    char* outputPath = argv[2];
    int k = 3;                         // kernel size, 3 x 3 by default
    if (argc > 3) k = atoi(argv[3]);

    if (k < 1 || k % 2 == 0) {
        cout << "Kernel size must be an odd number (3, 5, 7, ...)" << endl;
        return 1;
    }

    // read the image
    int width, height, channels;
    unsigned char* input = inputImage(inputPath, &width, &height, &channels);
    if (input == NULL) {
        cout << "Cannot read image " << inputPath << endl;
        return 1;
    }

    // the result goes into a separate array, so the input is never changed
    unsigned char* output = new unsigned char[width * height * channels];
    float* kernel = createKernel(k);

    /*Start time*/
    clock_t start = clock();

    // blur every pixel, one after another
    for (int row = 0; row < height; row++) {
        for (int col = 0; col < width; col++) {
            blurPixel(input, 0, &output[(row * width + col) * channels],
                      row, col, width, height, channels, kernel, k);
        }
    }

    /*Stop time and calculate duration*/
    double duration = (double)(clock() - start) / CLOCKS_PER_SEC * 1000;

    if (!createImage(outputPath, output, width, height, channels)) {
        cout << "Cannot save image " << outputPath << endl;
        return 1;
    }

    cout << "Sequential version" << endl;
    cout << "Image: " << width << " x " << height << ", channels: " << channels << endl;
    cout << "Kernel: " << k << " x " << k << endl;
    cout << "Time: " << duration << " ms" << endl;

    stbi_image_free(input);
    delete[] output;
    delete[] kernel;
    return 0;
}
