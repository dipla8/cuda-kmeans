#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "qdbmp.h"

__global__ void loop1(UCHAR* gpu_bmpData, UCHAR* gpu_palette, UINT* gpu_cluster, 
                      UINT width, UINT height, UINT noClusters, MEANS* gpu_means, 
                      UINT bytes_per_row, UCHAR bytes_per_pixel, UINT* gpu_noOfMoves) {
    int row = threadIdx.y + (blockIdx.y * blockDim.y);
    int col = threadIdx.x + (blockIdx.x * blockDim.x);
    if (row < height && col < width) {
        UCHAR r, g, b;
        UCHAR* pixel;
        UINT minDist = 100000000, dist, minCluster;
        pixel = gpu_bmpData + ((height - row - 1) * bytes_per_row + col * bytes_per_pixel); // Adjusted gpu_header reference
        if (bytes_per_pixel == 1) // Assuming 8-bit uses 1 byte per pixel
            pixel = gpu_palette + *pixel * 4;
        r = *(pixel + 2);
        g = *(pixel + 1);
        b = *(pixel + 0);
        for (int i = 0; i < noClusters; ++i) {
            dist = (UINT)(r - gpu_means[i].r) * (r - gpu_means[i].r) + 
                   (g - gpu_means[i].g) * (g - gpu_means[i].g) + 
                   (b - gpu_means[i].b) * (b - gpu_means[i].b);
            if (dist < minDist) {
                minDist = dist;
                minCluster = i;
            }
        }
        if (*(gpu_cluster + row * width + col) != minCluster) {
            *(gpu_cluster + row * width + col) = minCluster;
            atomicAdd((unsigned int*)gpu_noOfMoves, (unsigned int)1); // Use atomicAdd for thread safety
            //++(*gpu_noOfMoves);
	}
    }
}
__global__ void loop2(UCHAR* gpu_bmpData, UCHAR* gpu_palette, UINT* gpu_cluster, MEANS* gpu_means, UINT width, UINT height, UINT bytes_per_row, UINT bytes_per_pixel, int i, UINT* gpu_total){
	int row = threadIdx.y + (blockIdx.y * blockDim.y);
	int col = threadIdx.x + (blockIdx.x * blockDim.x);
	/*__shared__ UINT totr;
	__shared__ UINT totg;
	__shared__ UINT totb;
	__shared__ UINT sizeCluster;
	if(threadIdx.x == 0 && threadIdx.y == 0){
		totr = 0;
		totg = 0;
		totb = 0;
		sizeCluster = 0;
	}
	__syncthreads();*/
        if(row < height && col < width){
		if(gpu_cluster[row * width + col] == i){
			UCHAR* pixel = gpu_bmpData + ((height - row - 1) * bytes_per_row + col * bytes_per_pixel);
			if(bytes_per_pixel == 1)
				pixel = gpu_palette + *pixel * 4;
			/*
			//totr += *(pixel + 2);
        		atomicAdd((unsigned int *)&totr, (unsigned int) *(pixel + 2));
			//totg += *(pixel + 1);
        		atomicAdd((unsigned int *)&totg, (unsigned int) *(pixel + 1));
        		//totb += *(pixel + 0);
        		atomicAdd((unsigned int *)&totb, (unsigned int) *(pixel + 0));
        		//++sizeCluster;
        		atomicAdd((unsigned int *)&sizeCluster, (unsigned int) 1);
		*/
			atomicAdd((unsigned int *)&gpu_total[i * 4 + 0], (unsigned int)*(pixel + 2));
			atomicAdd((unsigned int *)&gpu_total[i * 4 + 1], (unsigned int)*(pixel + 1));
			atomicAdd((unsigned int *)&gpu_total[i * 4 + 2], (unsigned int)*(pixel + 0));
			atomicAdd((unsigned int *)&gpu_total[i * 4 + 3], 1);
		}
	}
	/*__syncthreads();
	if(!threadIdx.x && !threadIdx.y){
		atomicAdd((unsigned int*)&gpu_total[i * 4 + 0],(unsigned int) totr);
		atomicAdd((unsigned int*)&gpu_total[i * 4 + 1], (unsigned int)totg);
		atomicAdd((unsigned int*)&gpu_total[i * 4 + 2], (unsigned int)totb);
		atomicAdd((unsigned int*)&gpu_total[i * 4 + 3], (unsigned int)sizeCluster);
	}*/
}

__global__ void loop3(UCHAR* gpu_bmpData, UCHAR* gpu_palette, UINT* gpu_cluster, MEANS* gpu_means, UINT width, UINT height, UINT bytes_per_row, UCHAR bytes_per_pixel){
	int row = threadIdx.y + (blockIdx.y * blockDim.y);
	int col = threadIdx.x + (blockIdx.x * blockDim.x);
	if(row < height && col < width){
    		UCHAR*	pixel;
		UCHAR r = gpu_means[gpu_cluster[row * width + col]].r,
	    	      g = gpu_means[gpu_cluster[row * width + col]].g,
	     	      b = gpu_means[gpu_cluster[row * width + col]].b;
		pixel = gpu_bmpData + ( ( height - row - 1 ) * bytes_per_row + col * bytes_per_pixel );
		if ( bytes_per_pixel == 1)
			*pixel = gpu_cluster[row * width + col];
		else{
			*(pixel + 2) = r;
			*(pixel + 1) = g;
			*(pixel + 0) = b;
		}
	}
}

int main(int argc, char* argv[]) {
    BMP* bmp;
    UINT* cluster;
    UINT width, height;
    MEANS* means;
    UINT noClusters;
    UINT maxIterations = 10;
    UINT noOfMoves;
    UINT* gpu_total;
    UINT* cpu_total;
    cudaError_t err = cudaGetLastError();

    if (argc != 4) {
        fprintf(stderr, "Usage: %s <input file> <output file> <Number of Clusters>\n", argv[0]);
        return 1;
    }

    bmp = BMP_ReadFile(argv[1]);
    BMP_CHECK_ERROR(stdout, -1);
    width = BMP_GetWidth(bmp);
    height = BMP_GetHeight(bmp);
    UCHAR bytes_per_pixel = bmp->Header.BitsPerPixel >> 3;
    UINT bytes_per_row = bmp->Header.ImageDataSize / height;
    noClusters = (UINT)atoi(argv[3]);

    means = (MEANS*)calloc(noClusters, sizeof(MEANS));
    cluster = (UINT*)calloc(width * height, sizeof(UINT));
    if (!means || !cluster) {
        free(means);
        free(cluster);
        BMP_Free(bmp);
        return 1;
    }

    srand(time(NULL));
    for (int i = 0; i < noClusters; ++i) {
        UINT col = rand() % width;
        UINT row = rand() % height;
        UCHAR* pixel = bmp->Data + ((height - row - 1) * bytes_per_row + col * bytes_per_pixel);
        if (bmp->Header.BitsPerPixel == 8) {
            pixel = bmp->Palette + *pixel * 4;
        }
        means[i].r = *(pixel + 2);
        means[i].g = *(pixel + 1);
        means[i].b = *(pixel + 0);
    }

    // CUDA variables
    UCHAR *gpu_bmpData, *gpu_palette;
    UINT *gpu_cluster, *gpu_noOfMoves;
    MEANS* gpu_means;
    UINT iter = 0;
    dim3 blockSize(64,64); // Adjusted for better performance
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x, (height + blockSize.y - 1) / blockSize.y);

    cudaMalloc(&gpu_bmpData, height * bytes_per_row * sizeof(UCHAR));
    cudaMalloc(&gpu_palette, 256 * 4 * sizeof(UCHAR)); // Assuming palette size
    cudaMalloc(&gpu_cluster, width * height * sizeof(UINT));
    cudaMemset(gpu_cluster, 0, width * height * sizeof(UINT));
    cudaMalloc(&gpu_means, noClusters * sizeof(MEANS));
    cudaMalloc(&gpu_noOfMoves, sizeof(UINT));

    cudaMemcpy(gpu_bmpData, bmp->Data, height * bytes_per_row * sizeof(UCHAR), cudaMemcpyHostToDevice);
    if (bmp->Header.BitsPerPixel == 8 && bmp->Palette != NULL)
    	cudaMemcpy(gpu_palette, bmp->Palette, 256 *4 *sizeof(UCHAR), cudaMemcpyHostToDevice);
	//	cudaMemcpy(gpu_palette, bmp->Palette, 256 * 4 * sizeof(UCHAR), cudaMemcpyHostToDevice);
    //cudaMemset(gpu_cluster, cluster, width * height * sizeof(UINT), cudaMemcpyHostToDevice);
    cudaMemcpy(gpu_means, means, noClusters * sizeof(MEANS), cudaMemcpyHostToDevice);
    cpu_total = (UINT*)malloc(noClusters * 4 *sizeof(UINT));
    cudaMalloc(&gpu_total, noClusters * 4 * sizeof(UINT));

    do {
    	cudaMemset(gpu_total, 0, noClusters * 4 * sizeof(UINT));
        noOfMoves = 0;
        ++iter;
        printf("ITER %u\n", iter);
        //dim3 blockSize(32, 32); // Adjusted for better performance
        //dim3 gridSize((width + blockSize.x - 1) / blockSize.x, (height + blockSize.y - 1) / blockSize.y);
     	cudaMemset(gpu_noOfMoves, 0, sizeof(UINT));
	loop1<<<gridSize, blockSize>>>(gpu_bmpData, gpu_palette, gpu_cluster, width, height, 
                                       noClusters, gpu_means, bytes_per_row, bytes_per_pixel, gpu_noOfMoves);
	err = cudaGetLastError();
	if(err != cudaSuccess)
		printf("error in loop1: %s\n", cudaGetErrorString(err));
        //cudaDeviceSynchronize();
        cudaMemcpy(&noOfMoves, gpu_noOfMoves, sizeof(UINT), cudaMemcpyDeviceToHost);
	//cudaMemcpy(cluster, gpu_cluster, width * height * sizeof(UINT), cudaMemcpyDeviceToHost);

        if (noOfMoves > 0) {
           	    //#pragma omp parallel for
            //to be improved
	//
	//
	    //
		for (int i = 0; i < noClusters; ++i) {
			loop2<<<gridSize, blockSize>>>(gpu_bmpData, gpu_palette, gpu_cluster, gpu_means, width, height, bytes_per_row, bytes_per_pixel, i, gpu_total);
        		//cudaDeviceSynchronize();
			err = cudaGetLastError();
			if(err != cudaSuccess)
				printf("error in loop2: %s\n", cudaGetErrorString(err));
		//	cudaMemcpy(means, gpu_means, noClusters * sizeof(MEANS), cudaMemcpyDeviceToHost);
		/*
		UINT totr = 0, totg = 0, totb = 0, sizeCluster = 0;
                for (UINT row = 0; row < height; ++row) {
                    for (UINT col = 0; col < width; ++col) {
                        if (cluster[row * width + col] == i) {
                            UCHAR* pixel = bmp->Data + ((height - row - 1) * bytes_per_row + col * bytes_per_pixel);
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
            cudaMemcpy(gpu_means, means, noClusters * sizeof(MEANS), cudaMemcpyHostToDevice); // NOMIZW DE TO VAZW
        }
*/
		}
		cudaMemcpy(cpu_total, gpu_total, noClusters * 4 * sizeof(UINT), cudaMemcpyDeviceToHost);
		//cudaMemcpy(gpu_means, means, noClusters * sizeof(MEANS), cudaMemcpyHostToDevice);
		//cudaMemcpy(gpu_noOfMoves, &noOfMoves, sizeof(UINT), cudaMemcpyHostToDevice);
		for(int rep = 0; rep < noClusters; rep++){
			if(cpu_total[rep *4 + 3]){
				means[rep].r = (UCHAR)(cpu_total[rep * 4 + 0] / cpu_total[rep * 4 + 3]);
				means[rep].g = (UCHAR)(cpu_total[rep * 4 + 1] / cpu_total[rep * 4 + 3]);
				means[rep].b = (UCHAR)(cpu_total[rep * 4 + 2] / cpu_total[rep * 4 + 3]);
			}
		}
        	cudaMemcpy(gpu_means, means, noClusters * sizeof(MEANS), cudaMemcpyHostToDevice); // NOMIZW TO VAZW
	}
    } while (iter < maxIterations && noOfMoves > 0);
    //cudaMemcpy(means, gpu_means, noClusters * sizeof(MEANS), cudaMemcpyDeviceToHost);
    //dim3 blockSize(32, 32); // Adjusted for better performance
    //dim3 gridSize((width + blockSize.x - 1) / blockSize.x, (height + blockSize.y - 1) / blockSize.y);
   /*if(bytes_per_pixel == 1){ 
    for (int i = 0; i < noClusters; ++i) {
	bmp->Palette[i * 4 + 2] = means[i].r;
	bmp->Palette[i * 4 + 1] = means[i].g;
	bmp->Palette[i * 4 + 0] = means[i].b;
	bmp->Palette[i * 4 + 3] = 0;
    }
   }*/
    for (int i = 0; i < noClusters; ++i) 
        printf("means[%d] = (%d, %d, %d)\n", i, means[i].r, means[i].g, means[i].b);
	loop3<<<gridSize, blockSize>>>(gpu_bmpData, gpu_palette, gpu_cluster, gpu_means, width, height, bytes_per_row, bytes_per_pixel);
    	//cudaDeviceSynchronize();
	if(err != cudaSuccess)
		printf("error in loop3: %s\n", cudaGetErrorString(err));
	cudaMemcpy(bmp->Data, gpu_bmpData, height * bytes_per_row * sizeof(UCHAR), cudaMemcpyDeviceToHost);
	cudaMemcpy(means, gpu_means, noClusters * sizeof(MEANS), cudaMemcpyDeviceToHost);

    BMP_WriteFile(bmp, argv[2]);
    BMP_CHECK_ERROR(stdout, -2);

    cudaFree(gpu_bmpData);
    cudaFree(gpu_palette);
    cudaFree(gpu_cluster);
    cudaFree(gpu_means);
    cudaFree(gpu_noOfMoves);
    cudaFree(gpu_total);
    free(cpu_total);
    free(cluster);
    free(means);
    BMP_Free(bmp);
    return 0;
}
