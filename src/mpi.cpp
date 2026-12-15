// Low Pass Filter (blurring) - MPI version
// Usage: mpiexec -n <processes> mpi <input image> <output image> [kernel size]
//
// 1. Process 0 reads the image and broadcasts its size (MPI_Bcast).
// 2. The rows are split into strips, one strip per process (MPI_Scatterv).
// 3. To blur the first and last rows of its strip, a process also needs
//    k/2 rows from the strips above and below it (the "halo"). Neighbours
//    swap these rows with MPI_Sendrecv.
// 4. Every process blurs its own rows.
// 5. Process 0 collects the blurred strips (MPI_Gatherv) and saves the image.
#include <mpi.h>
#include <iostream>
#include <cstdlib>
#include "image.h"
#include "filter.h"
using namespace std;

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int size, rank;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    int width = 0, height = 0, channels = 0, k = 0;
    unsigned char* image = NULL;   // the whole image, only on process 0

    // ---- 1. process 0 reads the image -------------------------------------
    if (rank == 0) {
        k = 3;                              // kernel size, 3 x 3 by default
        if (argc > 3) k = atoi(argv[3]);

        if (argc < 3)
            cout << "Usage: mpiexec -n <p> mpi <input image> <output image> [kernel size]" << endl;
        else if (k < 1 || k % 2 == 0)
            cout << "Kernel size must be an odd number (3, 5, 7, ...)" << endl;
        else {
            image = inputImage(argv[1], &width, &height, &channels);
            if (image == NULL) cout << "Cannot read image " << argv[1] << endl;
        }
    }

    // send the image size and kernel size to every process
    int info[4] = { width, height, channels, k };
    MPI_Bcast(info, 4, MPI_INT, 0, MPI_COMM_WORLD);
    width = info[0];
    height = info[1];
    channels = info[2];
    k = info[3];

    if (width == 0) {        // process 0 could not read the image
        MPI_Finalize();
        return 1;
    }

    int half = k / 2;        // halo rows needed from each neighbour

    // every process needs at least 1 row, and at least `half` rows so that
    // its neighbours can get their whole halo from it
    if (height / size < 1 || height / size < half) {
        if (rank == 0) cout << "Too many processes for this image and kernel size" << endl;
        MPI_Finalize();
        return 1;
    }

    // ---- 2. split the rows between the processes ---------------------------
    // every process gets height/size rows; the first height%size processes
    // get one extra row. Counts and displacements are in bytes.
    int rowSize = width * channels;          // bytes in one row
    int* sendCounts = new int[size];
    int* displs = new int[size];
    int offset = 0;
    for (int p = 0; p < size; p++) {
        int rows = height / size;
        if (p < height % size) rows++;
        sendCounts[p] = rows * rowSize;
        displs[p] = offset;
        offset += sendCounts[p];
    }
    int myRows = sendCounts[rank] / rowSize;
    int myFirstRow = displs[rank] / rowSize;  // first image row of my strip

    // local array: [half rows from above] [my rows] [half rows from below]
    unsigned char* local = new unsigned char[(myRows + 2 * half) * rowSize];
    unsigned char* myPart = local + half * rowSize;   // where my rows start

    MPI_Barrier(MPI_COMM_WORLD);
    /*Start time*/
    double start_time = MPI_Wtime();

    MPI_Scatterv(image, sendCounts, displs, MPI_UNSIGNED_CHAR,
                 myPart, sendCounts[rank], MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);

    // ---- 3. halo exchange with the neighbours ------------------------------
    // MPI_PROC_NULL means "no neighbour": the first and last processes have
    // nothing above/below them, and sending to MPI_PROC_NULL does nothing.
    int up = (rank > 0) ? rank - 1 : MPI_PROC_NULL;
    int down = (rank < size - 1) ? rank + 1 : MPI_PROC_NULL;
    int haloSize = half * rowSize;
    MPI_Status status;

    // send my first rows up, receive the rows below my strip from down
    MPI_Sendrecv(myPart, haloSize, MPI_UNSIGNED_CHAR, up, 0,
                 myPart + myRows * rowSize, haloSize, MPI_UNSIGNED_CHAR, down, 0,
                 MPI_COMM_WORLD, &status);

    // send my last rows down, receive the rows above my strip from up
    MPI_Sendrecv(myPart + (myRows - half) * rowSize, haloSize, MPI_UNSIGNED_CHAR, down, 1,
                 local, haloSize, MPI_UNSIGNED_CHAR, up, 1,
                 MPI_COMM_WORLD, &status);

    // ---- 4. blur my rows ----------------------------------------------------
    float* kernel = createKernel(k);
    unsigned char* myResult = new unsigned char[myRows * rowSize];
    int localFirstRow = myFirstRow - half;   // image row stored in local row 0

    for (int row = myFirstRow; row < myFirstRow + myRows; row++) {
        for (int col = 0; col < width; col++) {
            blurPixel(local, localFirstRow,
                      &myResult[((row - myFirstRow) * width + col) * channels],
                      row, col, width, height, channels, kernel, k);
        }
    }

    // ---- 5. collect the blurred strips on process 0 ------------------------
    unsigned char* output = NULL;
    if (rank == 0) output = new unsigned char[height * rowSize];

    MPI_Gatherv(myResult, sendCounts[rank], MPI_UNSIGNED_CHAR,
                output, sendCounts, displs, MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);

    /*Stop time and calculate duration*/
    double end_time = MPI_Wtime();
    double duration = (end_time - start_time) * 1000;

    if (rank == 0) {
        if (!createImage(argv[2], output, width, height, channels))
            cout << "Cannot save image " << argv[2] << endl;

        cout << "MPI version" << endl;
        cout << "Image: " << width << " x " << height << ", channels: " << channels << endl;
        cout << "Kernel: " << k << " x " << k << endl;
        cout << "Processes: " << size << endl;
        cout << "Time: " << duration << " ms" << endl;

        stbi_image_free(image);
        delete[] output;
    }

    delete[] sendCounts;
    delete[] displs;
    delete[] local;
    delete[] myResult;
    delete[] kernel;

    MPI_Finalize();
    return 0;
}
