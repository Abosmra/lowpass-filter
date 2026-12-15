// Low Pass Filter (blurring) - OpenMP version
// Usage: openmp <input image> <output image> [kernel size] [number of threads]
#include <omp.h>
#include <iostream>
#include <cstdlib>
#include "image.h"
#include "filter.h"
using namespace std;

int main(int argc, char** argv) {
    if (argc < 3) {
        cout << "Usage: openmp <input image> <output image> [kernel size] [threads]" << endl;
        return 1;
    }
    char* inputPath = argv[1];
    char* outputPath = argv[2];
    int k = 3;                                 // kernel size, 3 x 3 by default
    int nthreads = omp_get_max_threads();      // all cores by default
    if (argc > 3) k = atoi(argv[3]);
    if (argc > 4) nthreads = atoi(argv[4]);

    if (k < 1 || k % 2 == 0) {
        cout << "Kernel size must be an odd number (3, 5, 7, ...)" << endl;
        return 1;
    }
    if (nthreads < 1) {
        cout << "Number of threads must be at least 1" << endl;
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

    omp_set_num_threads(nthreads);   // set the number of threads

    /*Start time*/
    double start_time = omp_get_wtime();

    // collapse(2) joins the row and column loops, so the threads share
    // width * height pixels. Every pixel is independent (threads only read
    // input and write different pixels of output), so there is no race
    // condition and no critical/atomic is needed.
    // Every pixel takes the same work, so static schedule fits best.
    // Change it to schedule(dynamic, 5) or schedule(guided) to compare.
    #pragma omp parallel for collapse(2) schedule(static)
    for (int row = 0; row < height; row++) {
        for (int col = 0; col < width; col++) {
            blurPixel(input, 0, &output[(row * width + col) * channels],
                      row, col, width, height, channels, kernel, k);
        }
    }

    /*Stop time and calculate duration*/
    double end_time = omp_get_wtime();
    double duration = (end_time - start_time) * 1000;

    if (!createImage(outputPath, output, width, height, channels)) {
        cout << "Cannot save image " << outputPath << endl;
        return 1;
    }

    cout << "OpenMP version" << endl;
    cout << "Image: " << width << " x " << height << ", channels: " << channels << endl;
    cout << "Kernel: " << k << " x " << k << endl;
    cout << "Threads: " << nthreads << endl;
    cout << "Time: " << duration << " ms" << endl;

    stbi_image_free(input);
    delete[] output;
    delete[] kernel;
    return 0;
}
