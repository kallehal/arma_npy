# Armadillo → NumPy .npy helper

## Usage

```cpp
#include "arma_npy.hpp"
#include <armadillo>

int main() {
    arma::mat A = arma::randu<arma::mat>(4, 4);
    arma_npy::save_npy("matrix_col.npy", A, arma_npy::StorageOrder::ColumnMajor);
    arma_npy::save_npy("matrix_row.npy", A, arma_npy::StorageOrder::RowMajor);
}
```

```python
import numpy as np

col = np.load("matrix_col.npy")
row = np.load("matrix_row.npy")
```
