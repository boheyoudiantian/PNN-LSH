#pragma once
#include <vector>
#include <cmath>
#include <algorithm>
#include <iostream>
#include <hdf5.h>
#include <fstream>
#include <sstream>
#include <iomanip> 
#include <mutex>
#include <future>
#include <random>
#include <string>
#include <cassert>
#include <memory>
#include <unordered_set>
#include <boost/math/distributions/chi_squared.hpp>  // 头文件

using namespace std;

/**
 * @brief 读取HDF5文件中指定行的数据
 * 
 * @param file_path HDF5文件路径
 * @param dataset_name 数据集名称
 * @param row_index 行索引
 * @param audio_data 用于存储读取数据的数组
 * @param d 数据维度
 * @param dataset_id 已打开的数据集句柄
 * @return true 成功读取
 * @return false 读取失败
 */
bool bool_read_hdf5_dataset_row(const std::string& file_path, const std::string& dataset_name, int row_index, double* audio_data, int d, hid_t dataset_id);

/**
 * @brief 计算候选项并计算距离
 * 
 * @param file_path HDF5文件路径
 * @param dataset_name 数据集名称
 * @param valueCount 值计数数组
 * @param threshold_value 阈值
 * @param n 数据数量
 * @param query 查询向量
 * @param d 数据维度
 * @param candidate 候选集合
 * @param min_maxdistance 最小最大距离
 * @param dresult 距离结果数组
 * @param dataset_id 已打开的数据集句柄
 * @return double 最小最大距离
 */
double find_candidates_and_compute_distances(const std::string& file_path, const std::string& dataset_name,  int* valueCount, int threshold_value, int n, const double* query, int d, std::vector<int>& candidate, double& min_maxdistance, double* dresult, hid_t dataset_id);

/**
 * @brief 读取HDF5文件中指定行的数据
 * 
 * @param file_path HDF5文件路径
 * @param dataset_name 数据集名称
 * @param k 行索引
 * @param query 用于存储读取数据的数组
 * @param d 数据维度
 * @param dataset_id 已打开的数据集句柄
 */
void read_query_dataset_row(const string& file_path, const string& dataset_name, int k, double* query, int d, hid_t dataset_id);

/**
 * @brief 计算两个向量的点积
 * 
 * @param query 查询向量
 * @param vector 被查询向量
 * @param d 数据维度
 * @return double 点积结果
 */
double dot_product(const double* query, const vector<double>& vector, int d);

/**
 * @brief 计算查询点
 * 
 * @param file_path 随机向量文件路径
 * @param query 查询向量
 * @param m 向量数量
 * @param d 数据维度
 * @param query_point 存储查询点的数组
 */
void compute_query_points(const string& file_path, const double* query, int m, int d, double* query_point);

/**
 * @brief 打印查询向量和查询点
 * 
 * @param query 查询向量
 * @param d 数据维度
 * @param query_point 查询点数组
 * @param m 查询点数量
 */
void print_arrays(const double* query, int d, const double* query_point, int m);

/**
 * @brief 计算不确定性处理后的欧式距离
 * 
 * @param query 查询向量
 * @param audio_data 音频数据
 * @param d 数据维度
 * @param candidate_index 候选项索引
 * @param dresult 距离结果数组
 * @return double 计算的距离
 */
double uncertain_euclidean_distance(const double* query, const double* audio_data, int d, int candidate_index, double *dresult);

/**
 * @brief 计算卡方分布的逆累积分布函数值
 * 
 * @param l 自由度
 * @param p 概率值
 * @return double 卡方分布的逆CDF值
 */
double chi_squared_inverse_cdf(int l, double p);

/**
 * @brief 将单次循环的结果写入文件
 * 
 * @param result_filename 结果文件名
 * @param candidate_filename 候选文件名
 * @param time_filename 时间文件名
 * @param i 当前循环索引
 * @param dresult 距离结果数组
 * @param candidate 候选集合
 * @param compute_time 计算时间
 * @param min_maxdistance 最小最大距离
 * @param num 数据数量
 */
void append_results_to_file(const std::string& result_filename, const std::string& candidate_filename, const std::string& time_filename, int i, double* dresult, const std::vector<int>& candidate,double compute_time, double min_maxdistance, const int num);

double normal_distribution_probability(double para);

/**
 * @brief 计算正态分布概率
 * 
 * @param para w/s 值
 * @return double 正态分布概率值
 */
double normal_distribution_probability(double para){
    
    // 计算概率: p = erf( (w/s) / sqrt(2) )
    double probability = std::erf(para / std::sqrt(2));
    // 返回累积分布函数的逆函数（即 p 值对应的卡方值）
    return probability;
}
/**
 * @brief 计算卡方分布的逆累积分布函数值
 * 
 * @param l 自由度
 * @param p 概率值
 * @return double 卡方分布的逆CDF值
 */
double chi_squared_inverse_cdf(int l, double p) {
    // 创建自由度为 l 的卡方分布
    boost::math::chi_squared_distribution<> chi_sq_dist(l);

    // 返回累积分布函数的逆函数（即 p 值对应的卡方值）
    return sqrt(boost::math::quantile(chi_sq_dist, p)/l);
}

/**
 * @brief 读取HDF5文件中指定行的数据
 * 
 * @param file_path HDF5文件路径
 * @param dataset_name 数据集名称
 * @param row_index 行索引
 * @param audio_data 用于存储读取数据的数组
 * @param d 数据维度
 * @param dataset_id 已打开的数据集句柄
 * @return true 成功读取
 * @return false 读取失败
 */
void read_query_dataset_row(const string& file_path, const string& dataset_name, int k, double* query, int d, hid_t dataset_id) {
    // 获取数据集的数据空间
    hid_t dataspace_id = H5Dget_space(dataset_id);

    // 获取数据集的维度信息
    hsize_t dims[2];
    H5Sget_simple_extent_dims(dataspace_id, dims, NULL);
    hsize_t num_rows = dims[0];  // 行数
    hsize_t num_cols = dims[1];  // 列数

    // 检查给定的行是否有效
    if (k < 0 || k >= num_rows) {
        cerr << "行索引超出范围: " << k << " (行数为: " << num_rows << ")" << endl;
        H5Sclose(dataspace_id);
        return;
    }

    // 检查数组大小是否匹配
    if (d != num_cols) {
        cerr << "列数不匹配: " << d << " (实际列数为: " << num_cols << ")" << endl;
        H5Sclose(dataspace_id);
        return;
    }

    // 定义读取时的超空间
    hsize_t offset[2] = { static_cast<hsize_t>(k), 0 };  // 从第k行开始，列从0开始
    hsize_t count[2] = { 1, num_cols };                  // 读取1行，所有列
    H5Sselect_hyperslab(dataspace_id, H5S_SELECT_SET, offset, NULL, count, NULL);

    // 创建内存数据空间
    hid_t memspace_id = H5Screate_simple(2, count, NULL);

    // 读取数据
    herr_t status = H5Dread(dataset_id, H5T_NATIVE_DOUBLE, memspace_id, dataspace_id, H5P_DEFAULT, query);
    if (status < 0) {
        cerr << "读取数据集失败" << endl;
    }
    else {
        // 可以选择打印成功信息，已被注释
        // cout << "成功读取第 " << k << " 行数据!" << endl;
    }

    // 关闭资源
    H5Sclose(memspace_id);
    H5Sclose(dataspace_id);
}

/**
 * @brief 计算两个向量的点积
 * 
 * @param query 查询向量
 * @param vector 被查询向量
 * @param d 数据维度
 * @return double 点积结果
 */
double dot_product(const double* query, const vector<double>& vector, int d) {
    double result = 0.0;
    for (int i = 0; i < d; ++i) {
        result += query[i] * vector[i];
    }
    return result;
}

/**
 * @brief 读取random_vectors.txt中的前m行与query做点积，并将结果存储到query_point数组中
 * 
 * @param file_path 随机向量文件路径
 * @param query 查询向量
 * @param m 向量数量
 * @param d 数据维度
 * @param query_point 存储查询点的数组
 */
void compute_query_points(const string& file_path, const double* query, int m, int d, double* query_point) {
    ifstream file(file_path);
    if (!file.is_open()) {
        cerr << "无法打开文件: " << file_path << endl;
        return;
    }

    string line;
    int line_count = 0;

    while (getline(file, line) && line_count < m) {
        istringstream iss(line);
        vector<double> vector(d);
        for (int i = 0; i < d; ++i) {
            iss >> vector[i];  // 将每行的d个维度存入vector
        }

        // 计算点积并保存到query_point数组中
        query_point[line_count] = dot_product(query, vector, d);
        ++line_count;
    }

    if (line_count < m) {
        cerr << "文件中的行数不足" << m << "行" << endl;
    }

    file.close();
}

/**
 * @brief 计算不确定性处理后的欧式距离函数
 * 
 * @param query 查询向量
 * @param audio_data 音频数据
 * @param d 数据维度
 * @param candidate_index 候选项索引
 * @param dresult 距离结果数组
 * @return double 计算的距离
 */
double uncertain_euclidean_distance(const double* query, const double* audio_data, int d, int candidate_index, double *dresult) {
    double sum = 0.0;
    int threshold = d * 0.1; // 前10%的维度进行特殊处理
    double min_sum = 0.0;
    int index = candidate_index;
    double mid = 0.0;
    // 处理前10%的维度
    for (int i = 0; i < threshold; ++i) {
        double x = audio_data[i];
        double lower_bound = 0.95 * x;
        double upper_bound = 1.05 * x;

        // 计算与query[i]的距离，取较大的距离作为差值
        double dist1 = std::abs(query[i] - lower_bound);
        double dist2 = std::abs(query[i] - upper_bound);
        double max_dist = std::max(dist1, dist2);
        double min_dist = std::min(dist1, dist2);
        // 计算最小距离
        if (query[i] >= lower_bound && query[i] <= upper_bound) {
            // 如果 query[i] 在区间 [lower_bound, upper_bound] 内，距离为 0
            min_sum += 0.0;
        }
        else{
            min_sum += min_dist * min_dist;
        }
        sum += max_dist * max_dist;  // 取较大距离的平方
    }

    // 处理后90%的维度，按正常的欧式距离计算
    for (int i = threshold; i < d; ++i) {
        double diff = query[i] - audio_data[i];
        mid += diff * diff;  // 正常欧式距离平方
    }
    sum += mid;
    min_sum += mid;
    dresult[index] = std::sqrt(min_sum);
    return std::sqrt(sum);
}

/**
 * @brief 将单次循环的结果写入文件
 * 
 * @param result_filename 结果文件名
 * @param candidate_filename 候选文件名
 * @param time_filename 时间文件名
 * @param i 当前循环索引
 * @param dresult 距离结果数组
 * @param candidate 候选集合
 * @param compute_time 计算时间
 * @param min_maxdistance 最小最大距离
 * @param num 数据数量
 */
void append_results_to_file(const std::string& result_filename, const std::string& candidate_filename, const std::string& time_filename, int i, double* dresult, const std::vector<int>& candidate,double compute_time, double min_maxdistance, const int num) {
    // 打开 result 文件并追加内容
    std::ofstream result_file(result_filename, std::ios::app); // 以追加模式打开
    if (!result_file.is_open()) {
        std::cerr << "无法打开文件: " << result_filename << std::endl;
        return;
    }

    // 写入 result 文件，格式为：i  result_1  result_2  ...
    result_file << i; // 写入索引 i
    // 遍历 dresult 数组，找到小于等于 min_maxdistance 的元素的下标
    for (int j = 0; j < num; ++j) {  // 假设 num 是 dresult 的大小
        if (dresult[j] <= min_maxdistance) {
            result_file << " " << j; // 写入满足条件的下标 j
        }
    }
    result_file << "\n"; // 换行
    result_file.close(); // 关闭 result 文件

    // 打开 candidate 文件并追加内容
    std::ofstream candidate_file(candidate_filename, std::ios::app); // 以追加模式打开
    if (!candidate_file.is_open()) {
        std::cerr << "无法打开文件: " << candidate_filename << std::endl;
        return;
    }

    // 写入 candidate 文件，格式为：i  candidate_1  candidate_2  ...
    candidate_file << i << " " <<candidate.size() ; // 写入索引 i
    /* 取消注释以写入每个候选项
    for (const int& cand : candidate) {
        candidate_file << " " << cand; // 写入每个候选项
    }
    */
    candidate_file << "\n"; // 换行
    candidate_file.close(); // 关闭 candidate 文件

    // 将计算时间追加到时间文件中
    std::ofstream time_file(time_filename, std::ios::app);
    if (!time_file.is_open()) {
        std::cerr << "无法打开文件: " << time_filename << std::endl;
        return;
    }
    time_file << i << " " << compute_time << "\n"; // 写入索引和计算时间
    time_file.close(); // 关闭时间文件
}

/**
 * @brief 读取HDF5文件中指定行的数据
 * 
 * @param file_path HDF5文件路径
 * @param dataset_name 数据集名称
 * @param row_index 行索引
 * @param audio_data 用于存储读取数据的数组
 * @param d 数据维度
 * @param dataset_id 已打开的数据集句柄
 * @return true 成功读取
 * @return false 读取失败
 */
bool bool_read_hdf5_dataset_row(const std::string& file_path, const std::string& dataset_name, int row_index, double* audio_data, int d, hid_t dataset_id) {
    // 获取数据集的数据空间
    hid_t dataspace_id = H5Dget_space(dataset_id);

    // 获取数据集的维度信息
    hsize_t dims[2];
    H5Sget_simple_extent_dims(dataspace_id, dims, NULL);

    if (row_index >= dims[0]) {
        std::cerr << "行索引超出范围: " << row_index << std::endl;
        H5Sclose(dataspace_id);
        return false;
    }

    // 定义读取时的超空间
    hsize_t offset[2] = { static_cast<hsize_t>(row_index), 0 };
    hsize_t count[2] = { 1, dims[1] };
    H5Sselect_hyperslab(dataspace_id, H5S_SELECT_SET, offset, NULL, count, NULL);

    // 创建内存数据空间
    hid_t memspace_id = H5Screate_simple(2, count, NULL);

    // 读取数据
    herr_t status = H5Dread(dataset_id, H5T_NATIVE_DOUBLE, memspace_id, dataspace_id, H5P_DEFAULT, audio_data);
    if (status < 0) {
        std::cerr << "读取数据集失败" << std::endl;
        H5Sclose(memspace_id);
        H5Sclose(dataspace_id);
        return false;
    }

    // 关闭资源
    H5Sclose(memspace_id);
    H5Sclose(dataspace_id);

    return true;
}

/**
 * @brief 计算候选项并计算距离
 * 
 * @param file_path HDF5文件路径
 * @param dataset_name 数据集名称
 * @param valueCount 值计数数组
 * @param threshold_value 阈值
 * @param n 数据数量
 * @param query 查询向量
 * @param d 数据维度
 * @param candidate 候选集合
 * @param min_maxdistance 最小最大距离
 * @param dresult 距离结果数组
 * @param dataset_id 已打开的数据集句柄
 * @return double 最小最大距离
 */
double find_candidates_and_compute_distances(const std::string& file_path, const std::string& dataset_name,  int* valueCount, int threshold_value, int n, const double* query, int d, std::vector<int>& candidate, double& min_maxdistance, double* dresult, hid_t dataset_id) {
    // 直接通过 dataset_id 读取指定行的数据
    for (int i = 0; i < n; ++i) {
        if (valueCount[i] >= threshold_value || valueCount[i + n] >= threshold_value) {
            int candidate_index = i % n;
            valueCount[i] = valueCount[i + n] = -200;
            candidate.push_back(candidate_index);  
            
            // 分配内存用于存储读取的行数据
            std::vector<double> audio_data(d, 0.0);
            bool read_success = bool_read_hdf5_dataset_row(file_path, dataset_name, candidate_index, audio_data.data(), d, dataset_id);
            if (!read_success) {
                std::cerr << "读取候选项索引 " << candidate_index << " 的数据失败。" << std::endl;
                continue;
            }

            double distance = uncertain_euclidean_distance(query, audio_data.data(), d, candidate_index, dresult);
            if (distance < min_maxdistance) {
                min_maxdistance = distance;
            }
        }
    }

    return min_maxdistance;
}
