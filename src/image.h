// image.h - read and save images (uses the stb_image library)
#pragma once

#define STB_IMAGE_IMPLEMENTATION
#include "../third_party/stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "../third_party/stb_image_write.h"

// Read an image into one array of pixel values.
// The pixel at (row, col) starts at index (row * width + col) * channels.
// Gray images keep 1 channel, all other images are read as 3 channels (RGB).
// Transparency (alpha) is ignored. Returns NULL if the file cannot be read.
unsigned char* inputImage(const char* path, int* width, int* height, int* channels) {
    int fileChannels;
    if (!stbi_info(path, width, height, &fileChannels)) return NULL;

    if (fileChannels <= 2) *channels = 1;   // gray (or gray + alpha)
    else *channels = 3;                     // RGB (or RGB + alpha)

    return stbi_load(path, width, height, &fileChannels, *channels);
}

// Save the image as a PNG file. Returns true on success.
bool createImage(const char* path, unsigned char* image, int width, int height, int channels) {
    return stbi_write_png(path, width, height, channels, image, width * channels) != 0;
}
