#include <H5Cpp.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <sstream>
#include <chrono>
#include <iomanip>
#include <cstdlib>
#include <algorithm>
#include <cassert>

// 使用HDF5的命名空间
#ifndef H5_NO_NAMESPACE
    using namespace H5;
#endif

// 函数：读取随机向量
std::vector<std::vector<double>> read_random_vectors(const std::string& file_path) {
    std::vector<std::vector<double>> random_vectors;
    std::ifstream infile(file_path);
    if (!infile.is_open()) {
        std::cerr << "无法打开文件: " << file_path << std::endl;
        return random_vectors;
    }

    std::string line;
    size_t line_num = 0;
    while (std::getline(infile, line)) {
        line_num++;
        // 去除首尾空白字符
        std::stringstream ss(line);
        std::vector<double> vector;
        std::string token;
        bool valid = true;
        while (ss >> token) {
            try {
                double val = std::stod(token);
                vector.push_back(val);
            } catch (const std::invalid_argument& e) {
                std::cerr << "第 " << line_num << " 行包含非数字字符，已跳过。错误: " << e.what() << std::endl;
                valid = false;
                break;
            }
        }
        if (valid && !vector.empty()) {
            random_vectors.emplace_back(std::move(vector));
        }
    }
    infile.close();
    return random_vectors;
}

// 结构体：哈希条目
struct HashEntry {
    double hash_val;
    double index;
};

// 函数：生成两个哈希值
std::pair<double, double> generate_hash_values(const double* row, size_t k, const std::vector<double>& random_vector, double perturb_range = 0.05) {
    // 分割不确定和确定的维度
    const double* uncertain_dimensions = row; // 前k维
    const double* certain_dimensions = row + k; // 后d - k维

    // 生成两个扰动后的哈希值
    double hash_val1 = 0.0;
    double hash_val2 = 0.0;

    for (size_t i = 0; i < k; ++i) {
        hash_val1 += (1.0 - perturb_range) * uncertain_dimensions[i] * random_vector[i];
        hash_val2 += (1.0 + perturb_range) * uncertain_dimensions[i] * random_vector[i];
    }

    for (size_t i = k; i < random_vector.size(); ++i) {
        hash_val1 += certain_dimensions[i - k] * random_vector[i];
        hash_val2 += certain_dimensions[i - k] * random_vector[i];
    }

    return {hash_val1, hash_val2};
}

// 函数：处理单个x值
int process_x(const std::string& x) {
    // 文件路径配置
    std::string random_vectors_path = "/root/autodl-tmp/sort/" + x + "/random_vectors.txt";
    std::string hdf5_path = "/root/autodl-tmp/dataset/" + x + ".hdf5";
    std::string output_folder = "/root/autodl-tmp/sort/" + x + "/";
    std::string hash_time_path = output_folder + "hash_time.txt";

    // 确保输出文件夹存在
    std::string mkdir_command = "mkdir -p " + output_folder;
    int ret = system(mkdir_command.c_str());
    if (ret != 0) {
        std::cerr << "无法创建输出文件夹: " << output_folder << std::endl;
        return 1;
    }

    // 读取随机向量
    std::cout << "读取 " << random_vectors_path << " 文件..." << std::endl;
    std::vector<std::vector<double>> random_vectors = read_random_vectors(random_vectors_path);
    size_t num_random_vectors = random_vectors.size();
    if (num_random_vectors == 0) {
        std::cerr << "未读取到任何随机向量，请检查 " << random_vectors_path << " 文件。" << std::endl;
        return 1;
    }
    std::cout << "共读取到 " << num_random_vectors << " 个随机向量。" << std::endl;

    // 打开 HDF5 文件并读取指定的数据集
    std::cout << "读取 " << hdf5_path << " 文件中的名为 'DataSet' 的数据集..." << std::endl;
    std::vector<double> data; // 单一的向量存储所有数据
    size_t n = 0, d = 0;
    size_t k = 0;
    try {
        H5File file(hdf5_path, H5F_ACC_RDONLY);

        // 检查是否存在名为 'DataSet' 的数据集
        htri_t exists = H5Lexists(file.getId(), "DataSet", H5P_DEFAULT);
        if (!exists) {
            throw std::runtime_error("HDF5 文件中不存在名为 'DataSet' 的数据集。");
        }

        DataSet dataset = file.openDataSet("DataSet");

        // 获取数据集的维度
        DataSpace dataspace = dataset.getSpace();
        int rank = dataspace.getSimpleExtentNdims();
        if (rank != 2) {
            throw std::runtime_error("'DataSet' 不是一个二维数据集。");
        }

        hsize_t dims[2];
        dataspace.getSimpleExtentDims(dims, NULL);
        n = static_cast<size_t>(dims[0]);
        d = static_cast<size_t>(dims[1]);
        std::cout << "找到数据集 'DataSet'，形状为: " << n << " 行, " << d << " 列。" << std::endl;

        // 计算前 10% 的列数，至少 1 列
        k = std::max(static_cast<size_t>( 1 *  d), static_cast<size_t>(1));
        std::cout << "前 10% 的列数: " << k << "。" << std::endl;

        // 读取整个数据集到内存
        std::cout << "加载数据集到内存中..." << std::endl;
        data.resize(n * d, 0.0); // 单一的向量存储所有数据
        // 假设数据集是以行优先存储
        dataset.read(data.data(), PredType::NATIVE_DOUBLE);
        std::cout << "数据集加载完成。" << std::endl;

    } catch (FileIException& error) {
        error.printErrorStack();
        return -1;
    } catch (DataSetIException& error) {
        error.printErrorStack();
        return -1;
    } catch (DataSpaceIException& error) {
        error.printErrorStack();
        return -1;
    } catch (std::exception& e) {
        std::cerr << "错误: " << e.what() << std::endl;
        return -1;
    }

    // 初始化记录时间的变量
    double total_hash_time = 0.0;
    double total_sort_time = 0.0;

    // 开始总计时
    auto total_start = std::chrono::high_resolution_clock::now();

    // 遍历每个随机向量并处理数据集
    for (size_t i = 0; i < 5; ++i) {
        std::cout << "\n开始处理 " << x << " 的第 " << (i + 1) << "/" << num_random_vectors << " 个随机向量..." << std::endl;
        // 检查随机向量的维度是否匹配
        if (random_vectors[i].size() != d) {
            std::cerr << "随机向量 " << i << " 的维度 (" << random_vectors[i].size() << ") 与数据集不匹配 (" << d << ")，已跳过。" << std::endl;
            continue;
        }

        // 记录哈希开始时间
        auto hash_start = std::chrono::high_resolution_clock::now();

        // 预分配内存来存储所有哈希条目
        std::vector<HashEntry> hash_entries(2 * n);
        if (hash_entries.size() != 2 * n) {
            std::cerr << "无法正确分配 hash_entries 内存。" << std::endl;
            return -1;
        }

        // 处理当前随机向量，逐行处理
        for (size_t row_idx = 0; row_idx < n; ++row_idx) {
            const double* row_ptr = &data[row_idx * d];
            auto hash_vals = generate_hash_values(row_ptr, k, random_vectors[i]);

            // 生成对应的下标
            double index1 = static_cast<double>(row_idx);
            double index2 = static_cast<double>(row_idx + n);

            // 确保不超出范围
            if (2 * row_idx + 1 >= hash_entries.size()) {
                std::cerr << "hash_entries 索引越界: " << (2 * row_idx + 1) << " >= " << hash_entries.size() << std::endl;
                return -1;
            }

            // 存储到预分配的内存中
            hash_entries[2 * row_idx] = {hash_vals.first, index1};
            hash_entries[2 * row_idx + 1] = {hash_vals.second, index2};

            // 可选：每百万行打印一次进度
            if ((row_idx + 1) % 1000000 == 0) {
                std::cout << "    处理了 " << (row_idx + 1) << " 行。" << std::endl;
            }
        }

        // 记录哈希结束时间
        auto hash_end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> hash_elapsed = hash_end - hash_start;
        total_hash_time += hash_elapsed.count();

        std::cout << "  完成哈希计算。耗时: " << hash_elapsed.count() << " 秒。" << std::endl;

        // 记录排序开始时间
        auto sort_start = std::chrono::high_resolution_clock::now();

        // 排序哈希条目
        std::sort(hash_entries.begin(), hash_entries.end(), [](const HashEntry& a, const HashEntry& b) {
            return a.hash_val < b.hash_val;
        });

        // 定义当前哈希文件的路径，包含随机向量编号
        std::stringstream ss;
        ss << output_folder << "hash_vec_" << i << ".txt";
        std::string hash_file_path = ss.str();

        // 写入排序后的哈希条目到文件
        std::ofstream hf(hash_file_path, std::ios::trunc);
        if (!hf.is_open()) {
            std::cerr << "无法创建哈希文件: " << hash_file_path << std::endl;
            continue;
        }

        // 写入所有哈希条目
        for (const auto& entry : hash_entries) {
            hf << std::setprecision(17) << entry.hash_val << " " << entry.index << "\n";
        }
        hf.close();

        // 记录排序结束时间
        auto sort_end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> sort_elapsed = sort_end - sort_start;
        total_sort_time += sort_elapsed.count();

        std::cout << "  完成哈希文件 '" << hash_file_path << "' 的生成和排序。排序耗时: " << sort_elapsed.count() << " 秒。" << std::endl;
    }

    // 结束总计时
    auto total_end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> total_elapsed = total_end - total_start;
    double total_time = total_elapsed.count();

    // 写入 hash_time.txt 文件
    std::cout << "\n写入 " << hash_time_path << " 文件..." << std::endl;
    std::ofstream ht(hash_time_path, std::ios::trunc);
    if (!ht.is_open()) {
        std::cerr << "无法创建文件: " << hash_time_path << std::endl;
        return 1;
    }
    ht << std::fixed << std::setprecision(2);
    ht << "哈希时间: " << total_hash_time << " 秒\n";
    ht << "排序时间: " << total_sort_time << " 秒\n";
    ht << "总时间: " << total_time << " 秒\n";
    ht.close();
    std::cout << "哈希时间: " << total_hash_time << " 秒" << std::endl;
    std::cout << "排序时间: " << total_sort_time << " 秒" << std::endl;
    std::cout << "总时间: " << total_time << " 秒" << std::endl;
    std::cout << "所有哈希文件和时间记录已完成。" << std::endl;

    return 0;
}

int main() {
    // 定义所有需要处理的x值
    std::vector<std::string> x_values = {"sift1M", "deep1M","msong"};

    // 遍历每个x值并处理
    for (const auto& x : x_values) {
        std::cout << "\n===============================" << std::endl;
        std::cout << "开始处理数据集: " << x << std::endl;
        std::cout << "===============================\n" << std::endl;

        int result = process_x(x);
        if (result != 0) {
            std::cerr << "处理数据集 " << x << " 时发生错误，跳过。" << std::endl;
            continue;
        }

        std::cout << "\n完成处理数据集: " << x << std::endl;
    }

    std::cout << "\n所有数据集处理完成。" << std::endl;
    return 0;
}
