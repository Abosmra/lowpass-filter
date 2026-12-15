// filter.h - the low pass filter, used by all three versions
#pragma once

// Build a k x k low pass kernel: every weight is 1/(k*k),
// so the result is the average of the k x k neighbourhood.
float* createKernel(int k) {
    float* kernel = new float[k * k];
    for (int i = 0; i < k * k; i++) {
        kernel[i] = 1.0f / (k * k);
    }
    return kernel;
}

// Blur one pixel at (row, col) and write its channels into output.
//
// input    : rows of the image; input row 0 holds image row firstRow
//            (firstRow is 0 when input is the whole image; the MPI version
//            passes only part of the image)
// width, height : size of the WHOLE image
//
// Border handling = border replication: a neighbour outside the image is
// replaced by the nearest pixel on the edge of the image.
void blurPixel(unsigned char* input, int firstRow, unsigned char* output,
               int row, int col, int width, int height, int channels,
               float* kernel, int k) {
    int half = k / 2;   // number of neighbours on each side of the centre

    for (int c = 0; c < channels; c++) {          // R, G, B (or just gray)
        float sum = 0;

        for (int i = 0; i < k; i++) {             // kernel row
            for (int j = 0; j < k; j++) {         // kernel column
                // position of the neighbour in the image
                int r = row + i - half;
                int cl = col + j - half;

                // border replication: stay inside the image
                if (r < 0) r = 0;
                if (r > height - 1) r = height - 1;
                if (cl < 0) cl = 0;
                if (cl > width - 1) cl = width - 1;

                int index = ((r - firstRow) * width + cl) * channels + c;
                sum += kernel[i * k + j] * input[index];
            }
        }

        // round to the nearest whole value and keep it in 0..255
        int value = (int)(sum + 0.5f);
        if (value > 255) value = 255;
        output[c] = (unsigned char)value;
    }
}
