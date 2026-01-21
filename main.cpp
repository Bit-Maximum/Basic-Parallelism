#include <barrier>
#include <bit>
#include <complex>
#include <fstream>
#include <iostream>
#include <numbers>
#include <random>
#include <thread>
#include <vector>
#include <filesystem>
#include <omp.h>

using namespace std::numbers;


constexpr size_t RECURSION_THRESHOLD = 64;


void print_vector(const std::vector<std::complex<double>>& v) {
    for (std::size_t i = 0; i < v.size(); i++)
    {
        std::cout << "[" << i << "] " << std::fixed << v[i] << "\n";
    }
};

void randomize_vector(std::vector<std::complex<double>>& v) {
    std::uniform_real_distribution<double> unif(0, 100000);
    static std::random_device rd;
    std::default_random_engine re(rd());
    for (auto & i : v)
    {
        i = unif(re);
    }
};

bool approx_equal(const std::vector<std::complex<double>>& v,
                  const std::vector<std::complex<double>>& u) {
    for (std::size_t i = 0; i < v.size(); i++)
    {
        if (std::abs(v[i] - u[i]) > 0.0001)
        {
            std::cout << "Mismatch at index " << i
                      << ": " << v[i] << " != " << u[i]
                      << " (diff = " << std::abs(v[i] - u[i]) << ")"
                      << std::endl;
            return false;
        }
    }
    return true;
};


void dft_generic(const std::complex<double>* input, std::complex<double>* output, size_t n, std::complex<double> w, int inverse) {

    for (size_t k = 0; k < n; k++) {
        std::complex<double> sum(0.0, 0.0);
        std::complex<double> w_k = std::pow(w, static_cast<double>(k));
        std::complex<double> w_power = 1.0;

        for (size_t m = 0; m < n; m++) {
            sum += input[m] * w_power;
            w_power *= w_k;
        }

        output[k] = (inverse == -1) ? sum / static_cast<double>(n) : sum;
    }
}

void dft(const std::complex<double>* time, std::complex<double>* spectrum, size_t n, std::complex<double> w)
{
    dft_generic(time, spectrum, n, w, 1);
}

void idft(const std::complex<double>* spectrum, std::complex<double>* restored, size_t n, std::complex<double> w)
{
    dft_generic(spectrum, restored, n, w, -1);
}

void test_dft_correctness(size_t n) {
    std::cout << "======= Test DFT ==========" << std::endl;

    std::vector<std::complex<double>> original(n);
    randomize_vector(original);

    std::cout << std::endl << "====== Original signal =======" << std::endl;
    print_vector(original);

    std::vector<std::complex<double>> spectrum(n);
    std::complex<double> w1 = std::polar(1.0, -2.0 * pi_v<double> / n);
    dft(original.data(), spectrum.data(), n, w1);

    std::cout << std::endl << "===== Spectrum =======" << std::endl;
    print_vector(spectrum);

    // 3. Выполняем обратное DFT
    std::vector<std::complex<double>> restored(n);
    std::complex<double> w2 = std::polar(1.0, 2.0 * pi_v<double> / n);
    idft(spectrum.data(), restored.data(), n, w2);

    std::cout << std::endl << "====== Restored signal =========" << std::endl;
    print_vector(restored);

    std::cout << std::endl << "====== Check =========" << std::endl;
    if (!approx_equal(original, restored)) {
        std::cout << std::endl << "====== Error =========" << std::endl;
    } else {
        std::cout << std::endl << "====== OK =========" << std::endl;
    }
}

void fft_openmp_core(std::complex<double>* data, size_t n, int inverse, size_t depth = 0) {

    if (n <= 1) return;

    std::vector<std::complex<double>> even(n/2), odd(n/2);

#pragma omp parallel for if(depth == 0 && n > 1000)
    for (size_t i = 0; i < n/2; i++) {
        even[i] = data[2 * i];
        odd[i] = data[2 * i + 1];
    }

#pragma omp task shared(even) if(depth < omp_get_max_task_depth() && n > 1000)
    {
        fft_openmp_core(even.data(), n / 2, inverse, depth + 1);
    }

#pragma omp task shared(odd) if(depth < omp_get_max_task_depth() && n > 1000)
    {
        fft_openmp_core(odd.data(), n / 2, inverse, depth + 1);
    }

#pragma omp taskwait

#pragma omp parallel for if(depth == 0 && n > 1000)
    for (size_t i = 0; i < n / 2; i++) {
        double angle = (inverse == 1) ? -2.0 * pi_v<double> * i / n : 2.0 * pi_v<double> * i / n;
        std::complex<double> w = std::polar(1.0, angle);

        std::complex<double> t = w * odd[i];
        data[i] = even[i] + t;
        data[i + n / 2] = even[i] - t;
    }
}

void fft_recursive(std::complex<double>* data, size_t n, int inverse) {
#pragma omp parallel
#pragma omp single nowait
    {
        fft_openmp_core(data, n, inverse, 0);
    }
}

void fft_openmp(std::complex<double>* data, size_t n) {
    fft_recursive(data, n, 1);
}

void ifft_openmp(std::complex<double>* data, size_t n) {
    fft_recursive(data, n, -1);
#pragma omp parallel for
    for (size_t i = 0; i < n; i++) {
        data[i] /= static_cast<double>(n);
    }
}



// Зеркалит
static unsigned mirror[16] = {0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15 };

unsigned reverse_byte(unsigned byte) {
    return (mirror[byte & 15] << 4) | mirror[(byte >> 4) & 15];
}

unsigned reverse_short(unsigned v) {
    return reverse_byte(v & 0xFF) << 8 | reverse_byte(v >> 8);
}

unsigned reverse_int(unsigned v) {
    return reverse_short(v & 0xFFFF) << 16 | reverse_short(v >> 16);
}

unsigned long long reverse_ll(unsigned long long v) {
    return (unsigned long long) reverse_int(v & 0xFFFFFFFF) << 32 | reverse_int(v >> 32);
}

void reverse_bit_shuffle(const std::complex<double>* inp, std::complex<double>* out, std::size_t n)
{
    std::size_t shift = std::countl_zero<std::size_t>(n) + 1llu;
    for (std::size_t i = 0; i < n; i++)
    {
        out[reverse_ll(i) >> shift] = inp[i];
    }
}

struct thread_range
{
    std::size_t start, end;
};

thread_range thread_task_range(std::size_t task_count, std::size_t thread_count, std::size_t thread_id)
{
    auto tail = task_count % thread_count;
    auto task_size = task_count / thread_count;
    if (thread_id < tail)
        tail = ++task_size * thread_id;
    else
        tail += task_size * thread_id;
    size_t end = tail + task_size;
    return {tail, end };
}

void fft_core(const std::complex<double>* inp, std::complex<double>* out, std::size_t total_data, int inverse, std::size_t thread_count)
{
    reverse_bit_shuffle(inp, out, total_data);

    std::barrier<> bar(thread_count);
    auto thread_lambda = [&out, total_data, inverse, thread_count, &bar](std::size_t thread_id) {
        for (std::size_t group_length = 2; group_length <= total_data; group_length <<= 1)
        {
            if (thread_id + 1 <= total_data / group_length)
            {
                auto [start, end] = thread_task_range(total_data / group_length, thread_count, thread_id);
                for (std::size_t group = start; group < end; group++)
                {
                    for (std::size_t current = 0; current < group_length / 2; current++)
                    {
                        auto twist_factor = std::polar(1.0, -2 * std::numbers::pi_v<double> * current * inverse / group_length);
                        auto r1 = out[group_length * group + current];
                        auto r2 = out[group_length * group + current + group_length / 2];
                        out[group_length * group + current] = r1 + twist_factor * r2;
                        out[group_length * group + current + group_length / 2] = r1 - twist_factor * r2;
                    }
                }
            }
            bar.arrive_and_wait();
        }
        };

    std::vector<std::thread> threads(thread_count - 1);
    for (std::size_t thread_num = 1; thread_num < thread_count; thread_num++)
    {
        threads[thread_num - 1] = std::thread(thread_lambda, thread_num);
    }
    thread_lambda(0);
    for (auto& thread : threads)
    {
        thread.join();
    }
}

void fft(const std::complex<double>* inp, std::complex<double>* out, std::size_t total_data, std::size_t thread_count)
{
    fft_core(inp, out, total_data, 1, thread_count);
}

void inverse_fft(const std::complex<double>* inp, std::complex<double>* out, std::size_t total_data, std::size_t thread_count)
{
    fft_core(inp, out, total_data, -1, thread_count);
    for (std::size_t i = 0; i < total_data; i++)
    {
        out[i] /= static_cast<std::complex<double>>(total_data);
    }
}


int main()
{
    test_dft_correctness(8);

    const std::size_t exp_count = 10;
    constexpr std::size_t total_data = 1 << 5;
    std::vector<std::complex<double>> original(total_data), spectre(total_data), restored(total_data);

    std::cout << "Current dir: " << std::filesystem::current_path() << std::endl;
    auto base_dir = std::filesystem::current_path().parent_path();
    std::ofstream output(base_dir.append("output.csv"));
    if (!output.is_open())
    {
        std::cout << "Error while opening file" << std::endl;
        return -1;
    }
    output << "T,Time,Acceleration\n";

    randomize_vector(original);
    std::vector<std::complex<double>> original_copy = original;

    if (total_data <= 32) {
        std::cout << "----- Original Signal -----" << std::endl;
        print_vector(original_copy);
        std::cout << "--------------------" << std::endl << std::endl;
    }

    double time_sum_1;
    for (std::size_t i = 1; i <= std::thread::hardware_concurrency(); i++)
    {
        double time_sum = 0;
        auto t0 = std::chrono::steady_clock::now();

        for (std::size_t j = 0; j < exp_count; j++)
        {
            original = original_copy;
            auto t1 = std::chrono::steady_clock::now();
            fft(original.data(), spectre.data(), total_data, i);
            auto t2 = std::chrono::steady_clock::now();
            time_sum += std::chrono::duration_cast<std::chrono::milliseconds>(t2 - t1).count();

            inverse_fft(spectre.data(), restored.data(), total_data, i);

            if (!approx_equal(original, restored)) {
                std::cout << "FFT/IFFT mismatch in experiment " << j + 1 << "\n";
                break;
            }
        }

        auto total_time = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0);

        if (i == 1)
        {
            time_sum_1 = time_sum;
        }

        std::cout << "FFT: T = " << i << "\t| total experiment time: " << total_time.count() << "\t| avg fft time = "
            << time_sum / exp_count << "\tacceleration = " << (time_sum_1 / exp_count) / (time_sum / exp_count) << "\n";

        output << i << "," << time_sum / exp_count << "," << (time_sum_1 / exp_count) / (time_sum / exp_count) << std::endl;
    }

    if (total_data <= 32) {
        std::cout  << std::endl << "----- Restored Signal -----" << std::endl;
        print_vector(restored);
        std::cout << "---------------------------" << std::endl;
    }

    output.close();
    return 0;
}