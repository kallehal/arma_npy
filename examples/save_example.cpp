#include "../include/arma_npy.hpp"

#include <armadillo>
#include <iostream>

int main() {
    arma::mat A = {{1.0, 2.0, 3.0},
                   {4.0, 5.0, 6.0}};
    arma::cx_mat C = {
        {arma::cx_double{1.0, -1.0}, arma::cx_double{2.0, 0.5},
         arma::cx_double{3.0, -0.25}},
        {arma::cx_double{4.0, 1.5}, arma::cx_double{5.0, -2.5},
         arma::cx_double{6.0, 0.75}}};

    auto report = [](const std::string& path, arma::uword rows, arma::uword cols) {
        std::cout << "Wrote " << path << " (" << rows << " x " << cols << ")\n";
    };

    try {
        arma_npy::save_npy("col_major.npy", A, arma_npy::StorageOrder::ColumnMajor);
        report("col_major.npy", A.n_rows, A.n_cols);

        arma_npy::save_npy("row_major.npy", A, arma_npy::StorageOrder::RowMajor);
        report("row_major.npy", A.n_rows, A.n_cols);

        arma_npy::save_npy("complex_col_major.npy", C, arma_npy::StorageOrder::ColumnMajor);
        report("complex_col_major.npy", C.n_rows, C.n_cols);

        arma_npy::save_npy("complex_row_major.npy", C, arma_npy::StorageOrder::RowMajor);
        report("complex_row_major.npy", C.n_rows, C.n_cols);
    } catch (const std::exception& ex) {
        std::cerr << "Failed: " << ex.what() << '\n';
        return 1;
    }

    return 0;
}
