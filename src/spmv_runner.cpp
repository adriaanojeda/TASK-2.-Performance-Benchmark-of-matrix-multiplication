#include <iostream>
#include <vector>
#include <fstream>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstring>
#ifdef _OPENMP
#include <omp.h>
#endif

struct OptimizedBlock {
    int start_row;
    int end_row;
    int global_col_offset; 
    std::vector<double> data;
    std::vector<uint16_t> local_indices;
    std::vector<int> local_indptr;
};

struct CSRMatrix {
    int rows, cols, nnz;
    std::vector<int> indptr;
    std::vector<int> indices;
    std::vector<double> data;
};

bool load_binary_data(const char* filename, CSRMatrix& A, std::vector<double>& x, std::vector<double>& y_ref) {
    std::ifstream in(filename, std::ios::binary);
    if (!in) return false;

    int header[3];
    in.read((char*)header, sizeof(int) * 3);
    A.rows = header[0]; A.cols = header[1]; A.nnz = header[2];

    A.indptr.resize(A.rows + 1);
    A.indices.resize(A.nnz);
    A.data.resize(A.nnz);
    x.resize(A.cols);
    y_ref.resize(A.rows);

    in.read((char*)A.indptr.data(), A.indptr.size() * sizeof(int));
    in.read((char*)A.indices.data(), A.indices.size() * sizeof(int));
    in.read((char*)A.data.data(), A.data.size() * sizeof(double));
    in.read((char*)x.data(), x.size() * sizeof(double));
    in.read((char*)y_ref.data(), y_ref.size() * sizeof(double));
    
    return true;
}

std::vector<OptimizedBlock> convert_to_blocked_format(const CSRMatrix& A, int num_blocks) {
    std::vector<OptimizedBlock> blocks;
    int rows_per_block = (A.rows + num_blocks - 1) / num_blocks;

    std::cout << "--- Generando " << num_blocks << " Bloques de 16-bits ---" << std::endl;

    for (int b = 0; b < num_blocks; ++b) {
        int start_row = b * rows_per_block;
        int end_row = std::min((b + 1) * rows_per_block, A.rows);
        
        if (start_row >= A.rows) break;

        OptimizedBlock block;
        block.start_row = start_row;
        block.end_row = end_row;

        int start_ptr = A.indptr[start_row];
        int end_ptr = A.indptr[end_row];
        int nnz_block = end_ptr - start_ptr;

        if (nnz_block == 0) {
            blocks.push_back(block);
            continue;
        }

        int min_col = A.cols;
        int max_col = 0;
        for (int k = start_ptr; k < end_ptr; ++k) {
            if (A.indices[k] < min_col) min_col = A.indices[k];
            if (A.indices[k] > max_col) max_col = A.indices[k];
        }

        block.global_col_offset = min_col;

        if ((max_col - min_col) > 65535) {
        }

        block.data.reserve(nnz_block);
        block.local_indices.reserve(nnz_block);
        block.local_indptr.reserve((end_row - start_row) + 1);

        for (int i = start_row; i <= end_row; ++i) {
            block.local_indptr.push_back(A.indptr[i] - start_ptr);
        }

        for (int k = start_ptr; k < end_ptr; ++k) {
            block.data.push_back(A.data[k]);
            block.local_indices.push_back((uint16_t)(A.indices[k] - min_col));
        }

        blocks.push_back(block);
    }
    return blocks;
}

void spmv_optimized_parallel(const std::vector<OptimizedBlock>& blocks, const std::vector<double>& x, std::vector<double>& y) {
    const double* x_raw = x.data();

    #pragma omp parallel for
    for (size_t b = 0; b < blocks.size(); ++b) {
        const OptimizedBlock& block = blocks[b];
        if (block.data.empty()) continue;

        const double* val = block.data.data();
        const uint16_t* ind = block.local_indices.data();
        const int* ptr = block.local_indptr.data();
        
        const double* x_block_base = x_raw + block.global_col_offset;
        
        int num_rows_local = block.end_row - block.start_row;
        
        for (int i = 0; i < num_rows_local; ++i) {
            double sum = 0.0;
            int row_start = ptr[i];
            int row_end = ptr[i+1];

            for (int k = row_start; k < row_end; ++k) {
                sum += val[k] * x_block_base[ind[k]];
            }
            
            y[block.start_row + i] = sum;
        }
    }
}

void spmv_naive(const CSRMatrix& A, const std::vector<double>& x, std::vector<double>& y) {
    for (int i = 0; i < A.rows; ++i) {
        double sum = 0.0;
        int start = A.indptr[i];
        int end = A.indptr[i+1];
        for (int k = start; k < end; ++k) {
            sum += A.data[k] * x[A.indices[k]];
        }
        y[i] = sum;
    }
}


int main() {
    CSRMatrix A;
    std::vector<double> x, y_ref, y_opt, y_naive;

    const char* input_file = "data/processed/matrix_data.bin";
    
    std::cout << "Cargando datos desde: " << input_file << std::endl;
    if (!load_binary_data(input_file, A, x, y_ref)) {
        std::cerr << "Error: No se encuentra el archivo." << std::endl;
        std::cerr << "Asegurate de ejecutar desde la raiz 'TASK2' y haber ejecutado 'scripts/preprocess.py'" << std::endl;
        return 1;
    }

    std::cout << "\n--- EJECUTANDO VERSION NAIVE (32-bit) ---" << std::endl;
    y_naive.resize(A.rows, 0.0);
    auto start_naive = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < 50; ++i) {
        spmv_naive(A, x, y_naive);
    }
    auto end_naive = std::chrono::high_resolution_clock::now();
    double time_naive = std::chrono::duration<double>(end_naive - start_naive).count() / 50;
    std::cout << "Tiempo Naive: " << time_naive * 1000 << " ms" << std::endl;

    int num_threads = 1; 
    #ifdef _OPENMP 
    num_threads = omp_get_max_threads(); 
    #endif
    int num_blocks = (num_threads > 1) ? num_threads * 8 : 16;
    
    auto start_conv = std::chrono::high_resolution_clock::now();
    std::vector<OptimizedBlock> blocks = convert_to_blocked_format(A, num_blocks);
    auto end_conv = std::chrono::high_resolution_clock::now();
    
    std::cout << "\n--- EJECUTANDO VERSION OPTIMIZADA (16-bit) ---" << std::endl;
    y_opt.resize(A.rows, 0.0);
    auto start_opt = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < 50; ++i) {
        spmv_optimized_parallel(blocks, x, y_opt);
    }
    auto end_opt = std::chrono::high_resolution_clock::now();
    double time_opt = std::chrono::duration<double>(end_opt - start_opt).count() / 50;
    
    double speedup = time_naive / time_opt;
    double gbps = (A.nnz * (sizeof(double) + sizeof(uint16_t)) + A.rows * 20) / time_opt / 1e9;

    std::cout << "\n=== REPORTE FINAL ===" << std::endl;
    std::cout << "Tiempo Naive (32-bit):    " << time_naive * 1000 << " ms" << std::endl;
    std::cout << "Tiempo Optimizado (16-bit): " << time_opt * 1000 << " ms" << std::endl;
    std::cout << "SPEEDUP: " << speedup << "x" << std::endl;
    std::cout << "Ancho de Banda (Opt): " << gbps << " GB/s" << std::endl;

    return 0;
}