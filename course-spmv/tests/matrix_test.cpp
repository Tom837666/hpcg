// Run without arguments for offline tests, or pass a verified SuiteSparse directory.
#include "../src/matrix.hpp"

#include <iostream>

namespace {
void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template<class Action>
void expect_failure(Action action) {
    try { action(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("invalid input accepted");
}

Matrix parse(const std::string& content) {
    std::istringstream in(content);
    return matrix_detail::read_mtx(in, "in-memory test");
}

void test_format() {
    const std::string head = "%%MatrixMarket matrix coordinate real general\n";
    const Matrix a = parse(head + "% comment\n3 4 3\n3 1 2.5\n1 2 -1\n1 4 2e-2\n");
    check(a.rows == 3 && a.cols == 4 && a.ptr == std::vector<int>{0, 2, 2, 3} &&
          a.col == std::vector<int>{1, 3, 0} && a.val == std::vector<double>{-1, .02, 2.5},
          "unordered coordinates or empty rows");
    check(parse(head + "2 3 0\n").ptr == std::vector<int>{0, 0, 0}, "all zeros");
    for (const char* data : {"1 1 -1", "1 1 1\n0 1 1", "1 1 1\n1 2 1",
                             "2 2 1\n1 2", "2 2 1\n1 2 nan", "1 1 0\n1 1 4"})
        expect_failure([&] { parse(head + data); });
    expect_failure([&] { auto b = a; b.val.pop_back(); b.validate(); });
    expect_failure([&] { auto b = a; b.ptr[1] = 3; b.validate(); });
    expect_failure([&] { auto b = a; b.col[0] = b.cols; b.validate(); });
    expect_failure([&] {
        auto b = a;
        b.val[0] = std::numeric_limits<double>::infinity();
        b.validate();
    });
}

void test_symmetric() {
    const std::string real = "%%MatrixMarket matrix coordinate real symmetric\n";
    const std::string ints = "%%MatrixMarket matrix coordinate integer symmetric\n";
    const std::string pattern = "%%MatrixMarket matrix coordinate pattern symmetric\n";
    // Unordered coordinates, two diagonal entries, one empty row and a repeated edge.
    const auto a = parse(real + "% lower triangle\r\n4 4 5\r\n4 2 -2.5\n1 1 3\n"
                                "2 1 1.25e+0\n4 4 6\n4 2 0.5\n");
    check(a.ptr == std::vector<int>{0, 2, 5, 5, 8} &&
          a.col == std::vector<int>{0, 1, 3, 0, 3, 1, 3, 1} &&
          a.val == std::vector<double>{3, 1.25, -2.5, 1.25, .5, -2.5, 6, .5},
          "diagonal, duplicate or mirror in wrong position");
    const auto g = parse(pattern + "3 3 2\n3 1\n2 2\n");
    check(g.ptr == std::vector<int>{0, 1, 2, 3} && g.col == std::vector<int>{2, 1, 0} &&
          g.val == std::vector<double>{1, 1, 1}, "pattern mirror");
    check(parse(ints + "2 2 0").ptr == std::vector<int>{0, 0, 0}, "empty symmetric matrix");
    check(parse(ints + "2 2 2\n2\t1\t-9\n2 2 +1").val ==
              std::vector<double>{-9, -9, 1}, "signed integer mirror");

    for (const char* bad : {"2 3 0", "2 2 1\n1 2 7", "2 2 2\n2 1 4\n1 2 4",
                            "2 2 1\n2 1.5", "2 2 1\n2+1 4", "2 2 1\n2 1 7 8"})
        expect_failure([&] { parse(real + bad); });
    for (const char* bad : {"1.5", "1e1", "9223372036854775808"})
        expect_failure([&] { parse(ints + "1 1 1\n1 1 " + bad); });
    expect_failure([&] { parse(pattern + "1 1 1\n1 1 1"); });
    expect_failure([] { parse("%%MatrixMarket matrix coordinate complex symmetric\n1 1 0"); });
    expect_failure([] { parse("%%MatrixMarket matrix coordinate real skew-symmetric\n1 1 0"); });
    // Reject the expanded count before allocating billions of elements.
    try {
        parse(pattern + "2 2 2147483647\n2 1\n");
        throw std::runtime_error("accepted overflowing expansion");
    } catch (const std::runtime_error& e) {
        check(std::string(e.what()).find(":3: expanded entry count") != std::string::npos,
              "missing expanded count guard or source position");
    }

    // Independent dense oracle. Use integer-valued doubles for exact comparisons.
    std::mt19937 rng(1089);
    for (int trial = 0; trial < 128; ++trial) {
        const int n = 1 + int(rng() % 21), count = int(rng() % 100);
        std::vector<int> dense(n * n, 0);
        std::ostringstream text;
        text << ints << n << ' ' << n << ' ' << count << '\n';
        for (int p = 0; p < count; ++p) {
            int r = int(rng() % n), c = int(rng() % n);
            if (r < c) std::swap(r, c);
            const int value = int(rng() % 31) - 15;
            text << r + 1 << ' ' << c + 1 << ' ' << value << '\n';
            dense[r*n+c] += value;
            if (r != c) dense[c*n+r] += value;
        }
        const auto m = parse(text.str());
        for (int i = 0; i < n; ++i) {
            double got = 0, expected = 0;
            for (int k = m.ptr[i]; k < m.ptr[i+1]; ++k) got += m.val[k] * (2*m.col[k]+1);
            for (int j = 0; j < n; ++j) expected += dense[i*n+j] * (2*j+1);
            check(got == expected, "symmetric SpMV differs from dense product");
        }
    }
}

void test_generators() {
    constexpr int n = 4096;
    for (int k : {4, 12, 24}) {
        const auto u = synthetic(n, k, "uniform");
        const auto c = synthetic(n, k, "clustered");
        const auto s = synthetic(n, k, "shuffled");
        const auto repeat = synthetic(n, k, "shuffled");
        check(s.val == repeat.val && s.col == repeat.col && s.ptr == repeat.ptr,
              "non-reproducible generator");
        check(s.ptr != c.ptr && u.val == c.val && u.val == s.val, "shuffle or value stream");
        int heavy = 0;
        for (int i = 0; i < n; ++i) {
            check(u.ptr[i + 1] - u.ptr[i] == k, "uniform row length");
            check(c.ptr[i + 1] - c.ptr[i] == (i < n/4 ? 13*k/4 : k/4), "clustered row length");
            const int len = s.ptr[i + 1] - s.ptr[i];
            check(len == k/4 || len == 13*k/4, "shuffled row length");
            heavy += len == 13*k/4;
        }
        check(heavy == n/4, "shuffled histogram");
        for (const Matrix* m : {&u, &c, &s}) {
            check(m->ptr.back() == n*k, "synthetic nnz");
            std::vector<int> seen(n, -1);
            for (int i = 0; i < n; ++i) {
                for (int p = m->ptr[i]; p < m->ptr[i + 1]; ++p) {
                    const int j = m->col[p];
                    check(seen[j] != i, "duplicate column");
                    check((j + n - i + 1024) % n < 2048, "column locality");
                    seen[j] = i;
                    check(m->val[p] != 0 && std::abs(m->val[p]) < 1, "generated value");
                }
            }
        }
    }
    expect_failure([] { synthetic(10, 4, "uniform"); });
    expect_failure([] { synthetic(8, 4, "clustered"); });
    expect_failure([] { synthetic(100, 4, "bad"); });
    expect_failure([] { stencil(0); });
    expect_failure([] { stencil(2000); });
    check(stencil(1).val == std::vector<double>{26}, "one-cell stencil");
    const auto a = stencil(3);
    check(a.rows == 27 && a.ptr.back() == 343 && a.ptr[1] == 8, "stencil sizes");
    for (int i = 0; i < a.rows; ++i) {
        for (int j = 0; j < a.cols; ++j) {
            bool near = true;
            for (int d : {1, 3, 9})
                near &= std::abs((i/d)%3 - (j/d)%3) <= 1;
            double value = 0;
            for (int p = a.ptr[i]; p < a.ptr[i + 1]; ++p)
                if (a.col[p] == j) value += a.val[p];
            check(value == (i == j ? 26 : (near ? -1 : 0)), "stencil entry");
        }
    }
}

void test_suitesparse(const std::string& directory) {
    const auto econ = load_mtx(directory + "/mac_econ_fwd500.mtx");
    const auto mail = load_mtx(directory + "/email-EuAll.mtx");
    check(econ.rows == 206500 && econ.cols == econ.rows && econ.ptr.back() == 1273389 &&
          econ.col[econ.ptr[7]] == 0 && std::abs(econ.val[econ.ptr[7]] - .0039808072245076) < 1e-16,
          "mac_econ_fwd500 data mismatch");
    check(mail.rows == 265214 && mail.cols == mail.rows && mail.ptr.back() == 420045 &&
          mail.col.front() == 1 && std::all_of(mail.val.begin(), mail.val.end(),
              [](double value) { return value == 1; }), "email-EuAll data mismatch");
    for (const Matrix* m : {&econ, &mail}) {
        int empty = 0, longest = 0;
        for (int i = 0; i < m->rows; ++i) {
            int length = m->ptr[i + 1] - m->ptr[i];
            longest = std::max(longest, length);
            empty += length == 0;
        }
        check(longest == (m == &econ ? 44 : 930) && empty == (m == &econ ? 0 : 39805),
              "wrong row boundaries");
    }
}
} // namespace

int main(int argc, char** argv) try {
    if (argc > 2) throw std::invalid_argument("usage: matrix_test [data_dir]");
    test_format();
    test_symmetric();
    test_generators();
    std::cout << "PASS: CSR validation, Matrix Market, 128 symmetric products, synthetic, stencil\n";
    if (argc == 2) {
        test_suitesparse(argv[1]);
        std::cout << "PASS: both SuiteSparse inputs\n";
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
}
