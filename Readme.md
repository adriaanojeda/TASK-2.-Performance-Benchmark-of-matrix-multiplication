# Tarea 2: Benchmark de Rendimiento — Multiplicación Matriz Dispersa (SpMV)

Este proyecto implementa un kernel SpMV optimizado en C++ y scripts de apoyo en Python. El objetivo es comparar el rendimiento entre una implementación CSR estándar (índices de 32 bits) y una implementación optimizada que usa índices comprimidos de 16 bits y técnicas de bloqueo para reducir la presión de ancho de banda.

## Estructura del proyecto

```
TASK2/
├── data/
│   ├── raw/            # Colocar aquí 'mc2depi.mat'
│   └── processed/      # Archivos binarios generados por Python (entrada para C++)
├── src/                # Código fuente C++ (kernel SpMV, runner)
├── scripts/            # Scripts Python (preprocesado, visualización)
├── build/              # Ejecutables compilados
└── results/            # Gráficos e informes de salida
```

## Requisitos

- Compilador C++: `g++` (MinGW en Windows o GCC en Linux)
- Python 3.x con las librerías: `numpy`, `scipy`, `matplotlib`

Instalación rápida (Python):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install numpy scipy matplotlib
```

## Cómo ejecutar

Desde la carpeta raíz `TASK2/`, sigue estos pasos:

### 1. Preprocesado

Convierte `mc2depi.mat` en binarios optimizados para el ejecutable C++:

```powershell
python scripts/preprocess.py
```

### 2. Compilación

Compila el motor C++ con optimizaciones:

```powershell
g++ -O3 -march=native src/spmv_runner.cpp -o build/spmv_runner.exe
```

(Si usas Linux/macOS, omite la extensión `.exe` y adapta el compilador.)

### 3. Ejecución del benchmark

Ejecuta los kernels Naive y Optimizado:

```powershell
# Windows PowerShell
.\build\spmv_runner.exe

# Unix/macOS
./build/spmv_runner
```

### 4. Visualización

Genera gráficos comparativos en `results/`:

```powershell
python scripts/plot_results.py
```

## Qué compara el benchmark

- **Naive CSR (32-bit)**: Implementación CSR estándar con índices de 32 bits.
- **Optimized Blocked (16-bit)**: Utiliza `uint16_t` para índices de columna locales, bloqueo de filas y hoisting de punteros para reducir accesos a memoria y cerrar la brecha de ancho de banda.

## Notas y recomendaciones

- Asegúrate de colocar `mc2depi.mat` en `data/raw/` antes de ejecutar el preprocesado.
- El preprocesado crea archivos en `data/processed/` que son leídos por `spmv_runner`.
- Para mediciones reproducibles, cierra procesos de fondo y desactiva escalado de frecuencia en el CPU si es posible.
- Usa `perf` (Linux) u herramientas de perfilado en Windows para análisis detallado de memoria/caché.

## Resultados esperados

La implementación optimizada busca reducir el coste de ancho de banda usando índices comprimidos y estructuras que favorezcan accesos secuenciales. En matrices con aproximadamente 4 no-ceros por fila, la limitación suele ser ancho de banda de memoria; las optimizaciones deben mostrar mejoras en tiempo por operación (SpMV) y en rendimiento por watt en arquitecturas con memoria limitada.

---

**Autor**: Adrián Ojeda Viera