#include <iostream>
#include <vector>
#include <omp.h>
#include <stdint.h>

struct OptimizedBlock {
    int start_row;
    int end_row;
    int global_col_offset;
    
    double* data;               
    uint16_t* local_indices;    
    int* local_indptr;          
};

void spmv_optimized_parallel(
    const std::vector<OptimizedBlock>& optimized_blocks,
    const double* x, 
    double* y       
) {
    #pragma omp parallel for
    for (int block_idx = 0; block_idx < optimized_blocks.size(); ++block_idx) {
        
        const OptimizedBlock& block = optimized_blocks[block_idx];
        
        const double* val = block.data;
        const uint16_t* ind_local = block.local_indices;
        const int* ptr_local = block.local_indptr;
        const int offset = block.global_col_offset;
        
        for (int i_local = 0; i_local < (block.end_row - block.start_row); ++i_local) {
            
            int i_global = block.start_row + i_local;
            
            double y_i = y[i_global];
            
            int start_k = ptr_local[i_local];
            int end_k = ptr_local[i_local + 1];
            
            for (int k = start_k; k < end_k; ++k) {
                
                double a_ij = val[k];
                uint16_t j_local = ind_local[k]; 

                int j_global = j_local + offset;
                
                y_i += a_ij * x[j_global];
            }
            
            y[i_global] = y_i;
        }
    }
}