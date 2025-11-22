import numpy as np
import scipy.io as sio
from scipy.sparse import csr_matrix, issparse
import os

def run_preprocessing():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    input_path = os.path.join(base_dir, "../data/raw/mc2depi.mat")
    output_path = os.path.join(base_dir, "../data/processed/matrix_data.bin")

    print(f"--- Buscando archivo en: {os.path.abspath(input_path)} ---")

    try:
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"No se encuentra el archivo: {input_path}")

        mat_contents = sio.loadmat(input_path)
        
        A = None
        
        if 'Problem' in mat_contents:
            print("Estructura 'Problem' detectada. Extrayendo campo 'A'...")
            problem_struct = mat_contents['Problem']
            try:
                A = problem_struct[0][0]['A']
            except IndexError:
                print("Error: No se pudo acceder a Problem[0][0]['A'].")
            except ValueError:
                print("Error: La clave 'A' no existe en la estructura.")
        elif 'A' in mat_contents:
            A = mat_contents['A']
        
        if A is None:
            raise ValueError("No se pudo encontrar la matriz dispersa 'A' dentro del archivo .mat")

        if issparse(A):
            print("Matriz dispersa detectada. Convirtiendo a CSR...")
            A = A.tocsr()
        else:
            print("Matriz densa o formato desconocido. Intentando conversión forzada...")
            A = csr_matrix(A)
        
        A.sort_indices() 
        
        rows, cols = A.shape
        nnz = A.nnz

        np.random.seed(42)
        x_vec = np.random.rand(cols).astype(np.float64)
        y_ref = A.dot(x_vec)

        print(f"Matriz extraída: {rows}x{cols}, NNZ: {nnz}")
        print(f"Densidad: {nnz/rows:.2f} nnz/fila")

        print(f"Exportando datos a '{os.path.abspath(output_path)}'...")
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        with open(output_path, "wb") as f:
            header = np.array([rows, cols, nnz], dtype=np.int32)
            header.tofile(f)
            
            A.indptr.astype(np.int32).tofile(f)
            A.indices.astype(np.int32).tofile(f)
            A.data.astype(np.float64).tofile(f)
            
            x_vec.astype(np.float64).tofile(f)
            y_ref.astype(np.float64).tofile(f)
            
        print("¡Exportación completa! Ahora ejecuta el código C++.")

    except Exception as e:
        print(f"\n ERROR: {e}")

if __name__ == "__main__":
    run_preprocessing()