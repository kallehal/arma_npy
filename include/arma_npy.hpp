#pragma once

#include <armadillo>

#include <complex>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace arma_npy {

enum class StorageOrder { RowMajor, ColumnMajor };

namespace detail {

template <typename T>
struct dependent_false : std::false_type {};

inline bool is_little_endian() {
    const std::uint16_t test = 0x0102;
    return reinterpret_cast<const unsigned char*>(&test)[0] == 0x02;
}

template <typename T>
constexpr const char* dtype_of() {
    if constexpr (std::is_same_v<T, bool>) {
        return "|b1";
    } else if constexpr (std::is_same_v<T, float>) {
        return "<f4";
    } else if constexpr (std::is_same_v<T, double>) {
        return "<f8";
    } else if constexpr (std::is_same_v<T, std::complex<float>>) {
        return "<c8";
    } else if constexpr (std::is_same_v<T, std::complex<double>>) {
        return "<c16";
    } else if constexpr (std::is_integral_v<T> && std::is_signed_v<T>) {
        if constexpr (sizeof(T) == 1) {
            return "|i1";
        } else if constexpr (sizeof(T) == 2) {
            return "<i2";
        } else if constexpr (sizeof(T) == 4) {
            return "<i4";
        } else if constexpr (sizeof(T) == 8) {
            return "<i8";
        }
    } else if constexpr (std::is_integral_v<T> && std::is_unsigned_v<T>) {
        if constexpr (sizeof(T) == 1) {
            return "|u1";
        } else if constexpr (sizeof(T) == 2) {
            return "<u2";
        } else if constexpr (sizeof(T) == 4) {
            return "<u4";
        } else if constexpr (sizeof(T) == 8) {
            return "<u8";
        }
    } else {
        static_assert(dependent_false<T>::value,
                      "arma_npy::save_npy: unsupported element type for .npy output");
        return "";
    }
}

inline std::string build_header(const std::string& dtype, bool fortran_order,
                                arma::uword rows, arma::uword cols) {
    std::ostringstream dict;
    dict << "{'descr': '" << dtype << "', 'fortran_order': "
         << (fortran_order ? "True" : "False") << ", 'shape': ("
         << rows << ", " << cols << "), }";

    std::string header = dict.str();
    // guarantee at least one space before newline
    header.push_back(' ');

    const std::string magic = "\x93NUMPY";
    const std::size_t header_payload = header.size() + 1;
    const std::size_t preamble = magic.size() + 2 /*version*/ + 2 /*len field*/;
    const std::size_t needs = preamble + header_payload;
    const std::size_t padding = (16 - (needs % 16)) % 16;
    header.append(padding, ' ');
    header.push_back('\n');

    if (header.size() > std::numeric_limits<std::uint16_t>::max()) {
        throw std::runtime_error("arma_npy: header too large for .npy v1.0 (shape metadata overflow)");
    }

    return header;
}

} // namespace detail

template <typename MatType>
void save_npy(const std::string& path, const MatType& mat,
              StorageOrder order = StorageOrder::ColumnMajor) {
    using elem_type = typename MatType::elem_type;

    if (!detail::is_little_endian()) {
        throw std::runtime_error("arma_npy currently supports little-endian hosts only");
    }

    std::ofstream os(path, std::ios::binary);
    if (!os) {
        throw std::runtime_error("arma_npy: unable to open file for writing: " + path);
    }

    const auto dtype = detail::dtype_of<elem_type>();
    const bool fortran = (order == StorageOrder::ColumnMajor);
    const std::string header = detail::build_header(dtype, fortran, mat.n_rows, mat.n_cols);

    const char magic[] = {static_cast<char>(0x93), 'N', 'U', 'M', 'P', 'Y'};
    os.write(magic, sizeof(magic));
    const char version[] = {1, 0};
    os.write(version, sizeof(version));

    const std::uint16_t header_len = static_cast<std::uint16_t>(header.size());
    const char header_len_le[2] = {static_cast<char>(header_len & 0xFF),
                                   static_cast<char>((header_len >> 8) & 0xFF)};
    os.write(header_len_le, sizeof(header_len_le));
    os.write(header.data(), header.size());

    if (!os) {
        throw std::runtime_error("arma_npy: failed while writing header to " + path);
    }

    if (mat.n_elem == 0) {
        return;
    }

    if (fortran) {
        os.write(reinterpret_cast<const char*>(mat.memptr()),
                 static_cast<std::streamsize>(sizeof(elem_type) * mat.n_elem));
    } else {
        std::vector<elem_type> buffer(mat.n_elem);
        const arma::uword rows = mat.n_rows;
        const arma::uword cols = mat.n_cols;
        for (arma::uword r = 0; r < rows; ++r) {
            for (arma::uword c = 0; c < cols; ++c) {
                buffer[r * cols + c] = mat(r, c);
            }
        }
        os.write(reinterpret_cast<const char*>(buffer.data()),
                 static_cast<std::streamsize>(sizeof(elem_type) * buffer.size()));
    }

    if (!os) {
        throw std::runtime_error("arma_npy: failed while writing data to " + path);
    }
}

}  // namespace arma_npy
