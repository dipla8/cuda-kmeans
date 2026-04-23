#include "qdbmp.h"     
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <omp.h> // Include OpenMP header

int main(int argc, char* argv[]) {
    BMP* bmp;
    UINT* cluster;   /* For each pixel position, it shows the cluster that this pixel belongs */
    UCHAR r, g, b;
    UINT width, height, row, col;
    UINT i;
    MEANS* means;   /* Holds the (R, G, B) means of each cluster */
    UINT noClusters;   /* Number of clusters, given by the user */
    UINT dist, minDist, minCluster, iter, maxIterations;
    UINT noOfMoves;     /* Total number of inter-cluster moves between two successive iterations */
    UINT totr, totb, totg, sizeCluster;
    UCHAR bytes_per_pixel;
    UINT bytes_per_row;
    UCHAR* pixel;

    if (argc != 4) {
        fprintf(stderr, "Usage: %s <input file> <output files> <Number of Clusters>\n", argv[0]);
        return 1;
    }

    bmp = BMP_ReadFile(argv[1]);
    BMP_CHECK_ERROR(stdout, -1);
    width = BMP_GetWidth(bmp);
    height = BMP_GetHeight(bmp);
    bytes_per_pixel = bmp->Header.BitsPerPixel >> 3;
    bytes_per_row = bmp->Header.ImageDataSize / height;
    noClusters = (UINT)atoi(argv[3]);
    means = (MEANS*)calloc(noClusters, sizeof(MEANS));
    srand(time(NULL));

    // Initialize cluster means with random pixel values
    for (i = 0; i < noClusters; ++i) {
        col = rand() % width;
        row = rand() % height;
        pixel = bmp->Data + ((bmp->Header.Height - row - 1) * bytes_per_row + col * bytes_per_pixel);
        if (bmp->Header.BitsPerPixel == 8) {
            pixel = bmp->Palette + *pixel * 4;
        }
        means[i].r = *(pixel + 2);
        means[i].g = *(pixel + 1);
        means[i].b = *(pixel + 0);
    }

    cluster = (UINT*)calloc(width * height, sizeof(UINT)); /* Important to also initialize all entries to 0 */
    if (cluster == NULL) {
        free(cluster);
        free(means);
        BMP_Free(bmp);
        return 1;
    }

    maxIterations = 10;
    iter = 0;
    do {
        noOfMoves = 0;
        ++iter;
        printf("ITER %u\n", iter);

        // Parallelize the cluster assignment
        #pragma omp parallel for reduction(+:noOfMoves) private(row, col, r, g, b, minDist, minCluster, dist, pixel)
        for (row = 0; row < height; ++row) {
            for (col = 0; col < width; ++col) {
                pixel = bmp->Data + ((bmp->Header.Height - row - 1) * bytes_per_row + col * bytes_per_pixel);
                if (bmp->Header.BitsPerPixel == 8) {
                    pixel = bmp->Palette + *pixel * 4;
                }
                r = *(pixel + 2);
                g = *(pixel + 1);
                b = *(pixel + 0);
                minDist = 100000000; /* Larger than the largest possible value */
                for (i = 0; i < noClusters; ++i) {
                    dist = (UINT)(r - means[i].r) * (r - means[i].r) +
                           (g - means[i].g) * (g - means[i].g) +
                           (b - means[i].b) * (b - means[i].b);
                    if (dist < minDist) {
                        minDist = dist;
                        minCluster = i;
                    }
                }
                if (*(cluster + row * width + col) != minCluster) {
                    *(cluster + row * width + col) = minCluster;
                    ++noOfMoves;
                }
            }
        }

        // Update cluster means
        if (noOfMoves > 0) {
            #pragma omp parallel for private(row, col, pixel, totr, totg, totb, sizeCluster)
            for (i = 0; i < noClusters; ++i) {
                totr = totg = totb = 0;
                sizeCluster = 0;
                for (row = 0; row < height; ++row) {
                    for (col = 0; col < width; ++col) {
                        if (*(cluster + row * width + col) == i) {
                            pixel = bmp->Data + ((bmp->Header.Height - row - 1) * bytes_per_row + col * bytes_per_pixel);
                            if (bmp->Header.BitsPerPixel == 8) {
                                pixel = bmp->Palette + *pixel * 4;
                            }
                            totr += *(pixel + 2);
                            totg += *(pixel + 1);
                            totb += *(pixel + 0);
                            ++sizeCluster;
                        }
                    }
                }
                if (sizeCluster > 0) {
                    means[i].r = (UCHAR)(totr / sizeCluster);
                    means[i].g = (UCHAR)(totg / sizeCluster);
                    means[i].b = (UCHAR)(totb / sizeCluster);
                }
            }
    		for (i = 0; i < noClusters; ++i)
        		printf("means[%u] = (%d, %d, %d)\n", i, means[i].r, means[i].g, means[i].b);
        }
    } while ((iter < maxIterations) && (noOfMoves > 0));


    // Assign cluster colors back to the image
    #pragma omp parallel for private(row, col, i, r, g, b)
    for (row = 0; row < height; ++row) {
        for (col = 0; col < width; ++col) {
            i = *(cluster + row * width + col);
            r = means[i].r;
            g = means[i].g;
            b = means[i].b;
            BMP_SetPixelRGB(bmp, col, row, r, g, b);
        }
    }

    BMP_WriteFile(bmp, argv[2]);
    BMP_CHECK_ERROR(stdout, -2);
    BMP_Free(bmp);
    free(cluster);
    free(means);
    return 0;
}

